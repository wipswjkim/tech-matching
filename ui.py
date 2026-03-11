import re
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="공공기술 매칭 프로그램", layout="wide")
st.title("공공기술 매칭 프로그램")

st.markdown("""
### 점수 설명
- **1차점수**: 입력한 기술 설명과 DB 기술의 의미 유사도를 계산한 점수입니다.  
  (전체 기술 유사도 60% + 입력한 기술 요소별 유사도 평균 40%)
- **최종점수**: 1차점수로 후보 기술을 찾은 뒤, AI가 문장 쌍을 다시 비교하여 계산한 최종 점수입니다.  
  (1차점수 40% + 재정렬 점수 60%)
""")

@st.cache_resource
def load_models():
    embed_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
    return embed_model, reranker

@st.cache_data
def load_data():
    df = pd.read_excel("공공기술 매칭 프로그램 DB_260311.xlsx")

    # 검색용 텍스트 구성
    df["search_text"] = (
        df["발명의 명칭"].fillna("") + " " +
        df["AI 요약"].fillna("") + " " +
        df["기술분야 요약"].fillna("") + " " +
        df["해결과제 요약"].fillna("") + " " +
        df["해결수단 요약"].fillna("") + " " +
        df["특징 요약"].fillna("") + " " +
        df["효과 요약"].fillna("")
    )

    embeddings = np.load("tech_embeddings.npy")
    return df, embeddings

def normalize_text(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text

# 너무 일반적인 단어는 가중치 낮춤
STOPWORDS = {
    "이동", "관리", "시스템", "서비스", "방법", "장치", "기술", "데이터", "정보", "기반"
}

# 복합기술에서 의미가 큰 표현은 가중치 높임
PRIORITY_KEYWORDS = {
    "초개인화", "소비행태", "이동경로", "행동예측", "세그먼트", "클러스터링",
    "가명정보", "데이터 결합", "추천", "수요예측", "위치데이터", "관광객"
}

def keyword_bonus(query_lines, doc_text):
    """
    단일 일반 키워드에 과하게 끌리지 않도록:
    - 불용성 일반 단어는 제외
    - 의미 큰 복합 키워드 위주로 소폭 가점
    """
    doc_text = str(doc_text)
    bonus = 0.0

    query_text = " ".join(query_lines)

    # 우선순위 키워드 보너스
    for kw in PRIORITY_KEYWORDS:
        if kw in query_text and kw in doc_text:
            bonus += 0.03

    # 줄 단위로 2글자 이상 핵심어만 약하게 반영
    for line in query_lines:
        tokens = re.findall(r"[가-힣A-Za-z0-9\-]+", line)
        for token in tokens:
            if len(token) < 2:
                continue
            if token in STOPWORDS:
                continue
            if token in doc_text:
                bonus += 0.003

    return bonus

embed_model, reranker = load_models()
df, tech_embeddings = load_data()

query_text = st.text_area(
    "찾고 싶은 기술을 여러 줄로 입력하세요",
    height=200,
    placeholder="검색할 기술의 내용을 입력하세요"
)

top_n = st.slider("결과 개수", min_value=5, max_value=20, value=5)

if st.button("검색"):
    lines = [normalize_text(line) for line in query_text.split("\n") if normalize_text(line)]

    if len(lines) == 0:
        st.warning("검색어를 입력하세요.")
    else:
        # 전체 기술 묶음
        query = " ".join(lines)

        # 1차 검색
        query_embedding = embed_model.encode([query])
        overall_scores = cosine_similarity(query_embedding, tech_embeddings)[0]

        # 요소별 검색
        element_score_list = []
        for line in lines:
            line_embedding = embed_model.encode([line])
            line_scores = cosine_similarity(line_embedding, tech_embeddings)[0]
            element_score_list.append(line_scores)

        if len(element_score_list) > 0:
            element_scores = sum(element_score_list) / len(element_score_list)
        else:
            element_scores = overall_scores

        df_result = df.copy()
        df_result["overall_similarity"] = overall_scores
        df_result["element_similarity"] = element_scores

        # 기본 1차점수
        df_result["similarity"] = (
            0.6 * df_result["overall_similarity"] +
            0.4 * df_result["element_similarity"]
        )

        # 키워드 보정점수
        df_result["keyword_bonus"] = df_result["search_text"].apply(lambda x: keyword_bonus(lines, x))
        df_result["similarity"] = df_result["similarity"] + df_result["keyword_bonus"]

        # 1차 후보 추출
        candidate_df = df_result.sort_values("similarity", ascending=False).head(50).copy()

        # 2차 rerank
        pairs = [(query, text) for text in candidate_df["search_text"].tolist()]
        rerank_scores = reranker.predict(pairs)

        candidate_df["rerank_score"] = rerank_scores

        # 최종점수
        candidate_df["final_score"] = (
            0.4 * candidate_df["similarity"] +
            0.6 * candidate_df["rerank_score"]
        )

        result = candidate_df.sort_values("final_score", ascending=False).head(top_n).copy()
        result = result.reset_index(drop=True)

        # 순번 컬럼 추가
        result["순번"] = result.index + 1

        st.subheader("검색 결과")

        table = pd.DataFrame()
        table["순번"] = result["순번"]
        table["발명의 명칭"] = result["발명의 명칭"]

        if "권리자" in result.columns:
            table["권리자"] = result["권리자"]
        elif "출원인" in result.columns:
            table["권리자"] = result["출원인"]
        else:
            table["권리자"] = ""

        if "출원일자" in result.columns:
            table["출원일자"] = result["출원일자"]
        elif "출원일" in result.columns:
            table["출원일자"] = result["출원일"]
        else:
            table["출원일자"] = ""

        if "AI 요약" in result.columns:
            table["AI 요약"] = result["AI 요약"]
        else:
            table["AI 요약"] = ""

        table["1차점수"] = result["similarity"].round(3)
        table["최종점수"] = result["final_score"].round(3)

        st.dataframe(table, use_container_width=True, hide_index=True)

        with st.expander("상세 결과 보기"):
            for _, row in result.iterrows():
                st.markdown(f"### {row['순번']}. {row.get('발명의 명칭', '')}")
                st.write("권리자:", row.get("권리자", row.get("출원인", "")))
                st.write("출원일자:", row.get("출원일자", row.get("출원일", "")))
                st.write("1차점수:", round(float(row["similarity"]), 3))
                st.write("최종점수:", round(float(row["final_score"]), 3))
                st.write("AI 요약:", row.get("AI 요약", ""))

                # 원문 PDF 링크
                pdf_link = (
                    row.get("원문pdf", "")
                    or row.get("원문 PDF", "")
                    or row.get("원문(PDF)링크", "")
                    or row.get("원문PDF링크", "")
                    or row.get("PDF 링크", "")
                )

                if pd.notna(pdf_link) and str(pdf_link).strip():
                    st.markdown(f"[원문 PDF 바로가기]({str(pdf_link).strip()})")

                st.write("---")