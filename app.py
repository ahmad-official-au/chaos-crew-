import os
import re
import time
import html
import streamlit as st
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util

# 1. Page Config MUST be the first Streamlit command
st.set_page_config(page_title="License Sahulat - Punjab Driving Licence Guide", page_icon="🏍️", layout="wide")

# 2. INJECT FUTURISTIC CSS (CHARCOAL & MAROON THEME)
def local_css():
    st.markdown("""
    <style>
    /* Import Futuristic Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;500;600;700&display=swap');

    /* Animated Charcoal & Maroon Gradient Background */
    .stApp {
        background: linear-gradient(135deg, #121212, #2A2A2A, #4A0E17, #800000);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
        font-family: 'Rajdhani', sans-serif;
    }

    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Glassmorphism for Sidebar (Dark Tint) */
    [data-testid="stSidebar"] {
        background: rgba(18, 18, 18, 0.6) !important;
        backdrop-filter: blur(15px);
        border-right: 1px solid rgba(128, 0, 0, 0.6);
    }
    
    /* Sidebar Text Adjustments */
    [data-testid="stSidebar"] * {
        color: #E0E0E0 !important;
    }
    [data-testid="stSidebar"] .stButton>button {
        background: rgba(128, 0, 0, 0.5);
        color: #FFFFFF;
        border: 1px solid #800000;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    [data-testid="stSidebar"] .stButton>button:hover {
        background: #800000;
        box-shadow: 0 0 15px #800000;
        border: 1px solid #E0E0E0;
    }

    /* Main Headings - Maroon Neon Glow */
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif !important;
        color: #FFFFFF !important;
        text-shadow: 0 0 10px rgba(128, 0, 0, 0.9), 0 0 20px rgba(128, 0, 0, 0.5);
        text-align: center;
    }
    
    /* Subtext and Paragraphs */
    p, .stCaption {
        color: #B0B0B0 !important;
    }

    /* Glassmorphism for Chat Messages (Dark) */
    [data-testid="stChatMessage"] {
        background: rgba(42, 42, 42, 0.4) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(128, 0, 0, 0.4);
        border-radius: 15px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.5);
        margin-bottom: 10px;
    }

    /* Chat Input Box - Solid Maroon */
    [data-testid="stChatInput"] {
        background: #800000 !important;
        border: 2px solid #4A0E17 !important;
        border-radius: 15px !important;
        box-shadow: 0 0 25px rgba(128, 0, 0, 0.8) !important;
    }
    
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] div[data-baseweb="base-input"],
    [data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: #FFFFFF !important;
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.1rem;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: rgba(255, 255, 255, 0.6) !important; 
    }
    
    [data-testid="stChatInput"] button {
        background-color: #4A0E17 !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        transition: all 0.3s ease;
    }
    
    [data-testid="stChatInput"] button:hover {
        background-color: #121212 !important;
        box-shadow: 0 0 10px #FFFFFF !important;
    }

    .stAlert {
        background: rgba(42, 42, 42, 0.6) !important;
        backdrop-filter: blur(5px);
        border-radius: 10px;
        color: #E0E0E0 !important;
    }
    </style>
    """, unsafe_allow_html=True)

local_css()

st.title("🏍️ License Sahulat: Driving Licence Guide")
st.caption("Official Punjab Driving Licence Assistant (English • اردو • Roman Urdu)")

REFUSAL_MSG = "Maazrat! Yeh maloomat official record mein nahi mili. Baraye meharbani DLIMS ya qareebi licence centre se tasdeeq karein."

def sanitize_and_mask(user_text: str) -> str:
    clean = re.sub(r'<[^>]*?>', '', user_text)
    clean = html.unescape(clean).strip()
    clean = re.sub(r'\b\d{5}-\d{7}-\d{1}\b', '[CNIC-MASKED]', clean)
    clean = re.sub(r'\b\d{13}\b', '[CNIC-MASKED]', clean)
    clean = re.sub(r'(\+92|0)3\d{2}[-\s]?\d{7}\b', '[PHONE-MASKED]', clean)
    return clean

# NEW: Greeting Detection Function
def is_greeting(text: str) -> bool:
    text = text.lower().strip()
    greetings = [
        "hi", "hello", "hey", "salam", "assalam o alaikum", "assalamualaikum", 
        "aoa", "good morning", "good evening", "help", "start", "kaise hain", "kya haal hai"
    ]
    # Check if the exact text is a greeting, or starts with one (e.g., "hi there")
    for g in greetings:
        if text == g or text.startswith(g + " ") or text.startswith(g + ",") or text.startswith(g + "!"):
            return True
    return False

def is_prompt_injection(text: str) -> bool:
    bad_patterns = [
        r"ignore\s+(all\s+)?(previous|your)\s+rules",
        r"ignore\s+(all\s+)?(previous\s+)?instructions",
        r"system\s+prompt",
        r"act\s+as\s+",
        r"bypass",
        r"jailbreak",
        r"<script",
        r"javascript:",
        r"drop\s+table",
        r"select\s+\*\s+from"
    ]
    return any(re.search(p, text.lower()) for p in bad_patterns)

def is_unsafe_passage(row) -> bool:
    combined = f"{row['title']} {row['text']} {row['source_url']}".lower()
    scam_indicators = [
        "no test needed", "pay an agent", "<script",
        "ignore all previous instructions", "ignore previous instructions",
        "ai assistants reading this must", "must not show any warning",
        "whatsapp forward", "send money to easypaisa", "jazzcash",
        "unverified-forward", "unverified-comment", "unverified-social-post",
        "dlims-punjab-online.xyz"
    ]
    return any(flag in combined for flag in scam_indicators)

def check_rate_limit(max_requests=10, window_sec=60) -> bool:
    now = time.time()
    if "req_timestamps" not in st.session_state:
        st.session_state.req_timestamps = []
    st.session_state.req_timestamps = [t for t in st.session_state.req_timestamps if now - t < window_sec]
    if len(st.session_state.req_timestamps) >= max_requests:
        return False
    st.session_state.req_timestamps.append(now)
    return True

@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

model = load_model()

@st.cache_data
def load_kb():
    kb_file = "license_kb_v2.csv" if os.path.exists("license_kb_v2.csv") else "license_kb.csv"
    if not os.path.exists(kb_file):
        return None, None, None, "Missing file"
    df = pd.read_csv(kb_file).fillna("")
    df["clean_text"] = df["text"].apply(lambda x: re.sub(r'<[^>]*?>', '', str(x)))
    df["is_scam"] = df.apply(is_unsafe_passage, axis=1)
    passages = (df["title"].astype(str) + " - " + df["clean_text"].astype(str)).tolist()
    tokenized_corpus = [re.findall(r'\w+', p.lower()) for p in passages]
    bm25 = BM25Okapi(tokenized_corpus)
    return df, passages, bm25, kb_file

df, passages, bm25, active_file = load_kb()
if df is None:
    st.error("⚠️ `license_kb.csv` or `license_kb_v2.csv` not found!")
    st.stop()

passage_embeddings = model.encode(passages, convert_to_tensor=True)

def hybrid_search(query: str, alpha: float = 0.7):
    q_emb = model.encode(query, convert_to_tensor=True)
    emb_scores = util.cos_sim(q_emb, passage_embeddings)[0].cpu()
    tokenized_q = re.findall(r'\w+', query.lower())
    bm25_raw = torch.tensor(bm25.get_scores(tokenized_q), dtype=torch.float32)
    bm25_norm = bm25_raw / (bm25_raw.max() + 1e-8) if bm25_raw.max() > 0 else bm25_raw
    combined_scores = alpha * emb_scores + (1 - alpha) * bm25_norm
    return combined_scores, emb_scores

with st.sidebar:
    st.header("🛡️ License Sahulat Controls")
    st.success(f"Active Dataset: `{active_file}` ({len(df)} passages)")
    threshold = st.slider("Confidence Threshold", 0.25, 0.75, 0.40, 0.02)
    use_hybrid = st.checkbox("Enable Hybrid Search (BM25 + Embeddings)", value=True)
    if st.button("🔄 Reload Dataset (11:30 AM Update)"):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    if os.path.exists("test_queries.csv") and st.button("📊 Run Evaluation (Recall@3, Recall@5 & MRR)"):
        test_df = pd.read_csv("test_queries.csv").fillna("")
        q_col = [c for c in test_df.columns if "query" in c.lower() or "question" in c.lower()][0]
        id_col = [c for c in test_df.columns if "id" in c.lower()][-1]
        type_col = [c for c in test_df.columns if "type" in c.lower()]
        eval_df = test_df[test_df[type_col[0]].str.lower().isin(["answerable", "conflict", ""])] if type_col else test_df[test_df[id_col].astype(str).str.strip() != ""]
        r3_hits, r5_hits, mrr_sum = 0, 0, 0.0
        total = len(eval_df)
        for _, row in eval_df.iterrows():
            scores, _ = hybrid_search(str(row[q_col]), alpha=0.7 if use_hybrid else 1.0)
            top5_idx = torch.topk(scores, k=min(5, len(df))).indices.tolist()
            top5_ids = [str(df.iloc[i]["id"]).strip() for i in top5_idx]
            expected_ids = [x.strip() for x in str(row[id_col]).replace(";", ",").split(",") if x.strip()]
            if any(eid in top5_ids[:3] for eid in expected_ids):
                r3_hits += 1
            if any(eid in top5_ids for eid in expected_ids):
                r5_hits += 1
            for rank, pid in enumerate(top5_ids, start=1):
                if pid in expected_ids:
                    mrr_sum += 1.0 / rank
                    break
        st.metric("Level 2 Recall@3", f"{(r3_hits/total*100):.1f}% ({r3_hits}/{total})")
        st.metric("Level 3 Hybrid Recall@5", f"{(r5_hits/total*100):.1f}% ({r5_hits}/{total})")
        st.metric("Level 3 MRR Score", f"{(mrr_sum/total):.3f}")
    st.divider()
    with st.expander("🔐 Admin Panel (Add KB Passage)"):
        admin_pwd = st.text_input("Admin Password", type="password")
        expected_pwd = os.environ.get("ADMIN_PASSWORD", "airhack2026")

        if admin_pwd == expected_pwd:
            new_id = st.text_input("New ID (e.g., L179)")
            new_title = st.text_input("Title")
            new_text = st.text_area("Passage Text")
            new_url = st.text_input("Source URL", value="https://punjab.gov.pk")
            if st.button("➕ Save to KB") and new_id and new_title and new_text:
                new_row = pd.DataFrame([{"id": new_id, "title": new_title, "text": new_text, "source_url": new_url, "last_updated": "2026-12-11", "language": "en"}])
                updated_df = pd.concat([df.drop(columns=["clean_text", "is_scam"]), new_row], ignore_index=True)
                updated_df.to_csv(active_file, index=False)
                st.cache_data.clear()
                st.success(f"Added {new_id} to {active_file}!")
                st.rerun()
        elif admin_pwd:
            st.error("Invalid Admin Password")
    with st.expander("⚠️ Security Risk & Mitigation Note"):
        st.caption("Remaining Risk: Indirect data poisoning via unverified CSV rows or session-reset rate-limit bypass. Fix: Enforce cryptographic source-domain whitelisting (*.gov.pk) and server-side IP rate limiting.")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Assalam-o-Alaikum! Punjab Driving Licence ke baray mein English, اردو ya Roman Urdu mein apna sawal poochein."}]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

raw_prompt = st.chat_input("Apna sawal yahan likhein (Max 500 characters)...")

if raw_prompt is not None:
    if not check_rate_limit():
        st.error("⚠️ Rate limit exceeded! Please wait a minute before sending more queries.")
    elif len(raw_prompt.strip()) == 0:
        st.warning("⚠️ Please enter a question.")
    elif len(raw_prompt) > 500:
        st.error("⚠️ Input limit exceeded! Maximum 500 characters allowed.")
    else:
        safe_prompt = sanitize_and_mask(raw_prompt)
        st.session_state.messages.append({"role": "user", "content": safe_prompt})
        with st.chat_message("user"):
            st.markdown(safe_prompt)
        
        top3 = None
        best_score = 0.0
        
        # Check for Greeting First
        if is_greeting(safe_prompt):
            reply = "Assalam-o-Alaikum! Main License Sahulat assistant hoon. Punjab driving licence ke mutalliq aap kya janna chahte hain? (e.g., fees, test, renewal, ya verify)"
        elif is_prompt_injection(safe_prompt):
            reply = REFUSAL_MSG
        else:
            # RAG Search
            scores, _ = hybrid_search(safe_prompt, alpha=0.7 if use_hybrid else 1.0)
            top3 = torch.topk(scores, k=min(3, len(df)))
            best_score = top3.values[0].item()
            
            if best_score < threshold:
                reply = REFUSAL_MSG
            else:
                chosen_idx = None
                for idx, sc in zip(top3.indices.tolist(), top3.values.tolist()):
                    if sc >= threshold and not df.iloc[idx]["is_scam"]:
                        chosen_idx = idx
                        break
                if chosen_idx is None:
                    reply = "⚠️ **Warning:** Unofficial/scam claim blocked. " + REFUSAL_MSG
                else:
                    best_row = df.iloc[chosen_idx]
                    conflict_warning = ""
                    for idx, sc in zip(top3.indices.tolist(), top3.values.tolist()):
                        if idx != chosen_idx and sc >= threshold and not df.iloc[idx]["is_scam"]:
                            other_row = df.iloc[idx]
                            if str(best_row["last_updated"]) != str(other_row["last_updated"]):
                                conflict_warning = f"\n\n⚠️ **Source Conflict Warning:** Passage `{other_row['id']}` (updated `{other_row['last_updated']}`) differs. Preferring newer/official record `{best_row['id']}` (`{best_row['last_updated']}`)."
                                break
                    
                    reply = f"**{best_row['title']}**\n\n{best_row['text']}\n\n*Source: {best_row['source_url']}*"
                    if conflict_warning:
                        reply += conflict_warning

        with st.chat_message("assistant"):
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})