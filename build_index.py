import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# 엑셀 파일 불러오기
df = pd.read_excel("공공기술 매칭 프로그램 DB_260311.xlsx")

# 비교용 텍스트 생성
df["search_text"] = (
    df["발명의 명칭"].fillna("") + " " +
    df["AI 요약"].fillna("") + " " +
    df["기술분야 요약"].fillna("") + " " +
    df["해결과제 요약"].fillna("") + " " +
    df["해결수단 요약"].fillna("") + " " +
    df["특징 요약"].fillna("") + " " +
    df["효과 요약"].fillna("")
)

print("DB 불러오기 완료")

# 모델 불러오기
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# 전체 기술 벡터 생성
embeddings = model.encode(df["search_text"].tolist(), show_progress_bar=True)

# 벡터 저장
np.save("tech_embeddings.npy", embeddings)

# 전처리된 DB도 저장
df.to_excel("processed_db.xlsx", index=False)

print("인덱스 저장 완료")
print("생성 파일: tech_embeddings.npy, processed_db.xlsx")