import streamlit as st
import requests
import json
import os
import numpy as np
import chromadb

OLLAMA_URL = "http://localhost:11434"
TUTOR_MODEL = "semi-tutor-v2"
EMBED_MODEL = "nomic-embed-text"
CHROMA_PATH = os.path.expanduser("~/ai_project/chroma_db")

st.set_page_config(page_title="Semi-Tutor AI | 나만의 반도체 학습 비서", page_icon="🔬", layout="wide")
st.title("🔬 Semi-Tutor: 직접 파인튜닝한 반도체 특화 AI 튜터")
st.caption(f"Custom Model: {TUTOR_MODEL} (Qwen2.5-7B QLoRA Fine-tuned on RTX 5060)")

# 기존 RAG ChromaDB 연동 (폴더가 있을 경우 자동 연결)
@st.cache_resource
def load_rag_collection():
    if not os.path.exists(CHROMA_PATH):
        return None
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        return client.get_collection(name="semiconductor_docs")
    except Exception:
        return None

collection = load_rag_collection()

def search_datasheet(query, top_k=2):
    if collection is None:
        return []
    res = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": [query]}
    )
    res.raise_for_status()
    q_vec = np.array(res.json()["embeddings"][0], dtype=np.float32)
    q_vec = (q_vec / (np.linalg.norm(q_vec) + 1e-10)).tolist()

    results = collection.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    docs = []
    if results["documents"] and results["documents"][0]:
        for text, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            docs.append({
                "source": meta.get("source", "PDF"),
                "page": meta.get("page", "?"),
                "text": text,
                "score": 1.0 - float(dist)
            })
    return docs

# --- 사이드바: 학습 모드 & 추천 주제 ---
with st.sidebar:
    st.header("🎯 학습 모드 선택")
    study_mode = st.radio(
        "원하는 공부 방식을 고르세요",
        [
            "💡 쉬운 비유 설명",
            "📝 시험 대비 핵심 요약",
            "❓ 4지선다 퀴즈 출제",
            "📄 데이터시트(RAG) 결합 질문",
        ],
    )

    st.divider()
    st.header("⚡ 빠른 개념 버튼")
    quick_topics = [
        "반도체 8대 공정 한눈에 정리",
        "포토 공정과 EUV 노광 원리",
        "트랜지스터(MOSFET) 스위치 원리",
        "DRAM과 NAND 플래시 메모리 차이",
        "AI 시대의 핵심 메모리 HBM",
        "팹리스 vs 파운드리 구조",
    ]
    clicked_topic = None
    for topic in quick_topics:
        if st.button(topic, use_container_width=True):
            clicked_topic = topic

    st.divider()
    if st.button("🗑️ 대화 기록 초기화"):
        st.session_state["tutor_messages"] = []
        st.rerun()

MODE_INSTRUCTIONS = {
    "💡 쉬운 비유 설명": "중학생도 단번에 이해할 수 있도록 일상생활 속 친숙한 비유를 들어서 쉽고 친절하게 설명해 줘.",
    "📝 시험 대비 핵심 요약": "핵심 동작 원리와 반드시 외워야 할 필수 용어 3가지를 번호를 매겨 시험 대비용으로 깔끔하게 요약해 줘.",
    "❓ 4지선다 퀴즈 출제": "이 주제에 대해 이해도를 점검할 수 있는 4지선다 객관식 문제 1문제를 출제하고, 아래에 접힌 느낌으로 정답과 상세 해설을 적어 줘.",
    "📄 데이터시트(RAG) 결합 질문": "제공된 실제 반도체 데이터시트 발췌 내용을 근거로 정확하게 설명하고, 학생이 이해하기 쉽게 풀어서 해설해 줘.",
}

SYSTEM_PROMPT = (
    "당신은 중고등학생 눈높이에 맞춰 반도체를 알기 쉽게 가르치는 전문 AI 튜터 '세미(Semi)'입니다. "
    "어려운 물리·전자공학 용어는 쉬운 비유로 풀어 설명하고, 핵심 내용을 구조화하여 친절하게 답변하세요."
)

if "tutor_messages" not in st.session_state:
    st.session_state["tutor_messages"] = []

for msg in st.session_state["tutor_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("궁금한 반도체 개념이나 공정 이름을 물어보세요...")
prompt_text = clicked_topic or user_input

if prompt_text:
    full_user_query = f"{prompt_text}\n\n[요청 스타일: {MODE_INSTRUCTIONS[study_mode]}]"
    rag_refs = []

    if study_mode == "📄 데이터시트(RAG) 결합 질문":
        rag_refs = search_datasheet(prompt_text, top_k=2)
        if rag_refs:
            ref_str = "\n\n".join([f"[{r['source']} - Page {r['page']}] {r['text']}" for r in rag_refs])
            full_user_query = f"[데이터시트 참고 자료]\n{ref_str}\n\n[질문]\n{full_user_query}"

    st.session_state["tutor_messages"].append({"role": "user", "content": f"**[{study_mode}]** {prompt_text}"})
    with st.chat_message("user"):
        st.markdown(f"**[{study_mode}]** {prompt_text}")

    with st.chat_message("assistant"):
        placeholder = st.empty()
        reply = ""
        stats = ""

        res = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": TUTOR_MODEL,
                "stream": True,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": full_user_query},
                ],
            },
            stream=True,
        )

        for line in res.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            if "message" in data and "content" in data["message"]:
                reply += data["message"]["content"]
                placeholder.markdown(reply + "▌")
            if data.get("done") and data.get("eval_count") and data.get("eval_duration"):
                sec = data["eval_duration"] / 1e9
                tps = data["eval_count"] / sec
                stats = f"\n\n---\n`🔬 모델: {TUTOR_MODEL} (직접 학습) | ⚡ RTX 5060 속도: {tps:.1f} tok/s ({sec:.2f}초)`"

        placeholder.markdown(reply + stats)

        if rag_refs:
            with st.expander("📎 함께 참고한 데이터시트 원문 근거"):
                for r in rag_refs:
                    st.markdown(f"**{r['source']} - Page {r['page']}** (유사도: `{r['score']:.3f}`)")
                    st.caption(r["text"])

    st.session_state["tutor_messages"].append({"role": "assistant", "content": reply + stats})
    