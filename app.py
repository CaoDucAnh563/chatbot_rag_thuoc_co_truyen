import os
import time
import uuid
from datetime import datetime, timezone
import requests
import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from sentence_transformers import CrossEncoder

st.set_page_config(
    page_title="Chatbot Y Học Cổ Truyền",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stChatMessage {
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 10px;
    }
    .source-card {
        background-color: rgba(46, 125, 50, 0.12);
        border-left: 4px solid #2e7d32;
        padding: 10px 15px;
        margin-bottom: 8px;
        border-radius: 4px;
        font-size: 0.9em;
        color: inherit;
    }
    .attachment-badge {
        display: inline-block;
        background-color: rgba(25, 118, 210, 0.15);
        border: 1px solid rgba(25, 118, 210, 0.4);
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.85em;
        margin-right: 6px;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)

env_path = os.path.join(os.path.dirname(__file__), "tools_and_tests", ".env")
load_dotenv(dotenv_path=env_path)

def get_secret_or_env(key_name):
    val = os.getenv(key_name)
    if not val:
        try:
            val = st.secrets.get(key_name)
        except Exception:
            val = None
    return val

# ==========================================
# 1. KHỞI TẠO GEMINI, CHROMADB & RERANKER
# ==========================================
@st.cache_resource
def load_gemini_client():
    api_key = get_secret_or_env("GOOGLE_API_KEY") or get_secret_or_env("GEMINI_API_KEY")
    if not api_key:
        st.error("Chưa tìm thấy GOOGLE_API_KEY hoặc GEMINI_API_KEY trong .env hoặc Streamlit Secrets!")
        st.stop()

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta")
    )

@st.cache_resource
def load_chroma_collection():
    db_path = os.path.join(os.path.dirname(__file__), "data", "chroma_db")
    vietnamese_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="bkai-foundation-models/vietnamese-bi-encoder"
    )
    chroma_client = chromadb.PersistentClient(path=db_path)
    return chroma_client.get_collection(
        name="y_hoc_co_truyen",
        embedding_function=vietnamese_ef
    )

@st.cache_resource
def load_reranker_model():
    return CrossEncoder("BAAI/bge-reranker-v2-m3")

with st.spinner("Đang khởi tạo cơ sở dữ liệu Vector..."):
    client = load_gemini_client()
    collection = load_chroma_collection()

# ==========================================
# 2. QUẢN LÝ LỊCH SỬ NHIỀU PHIÊN (SUPABASE / LOCAL)
# ==========================================
SUPABASE_URL = get_secret_or_env("SUPABASE_URL")
SUPABASE_KEY = get_secret_or_env("SUPABASE_KEY")
USE_SUPABASE = bool(SUPABASE_URL and SUPABASE_KEY)

def _supabase_headers(prefer=None):
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers

def fetch_all_sessions():
    if not USE_SUPABASE:
        return {}
    try:
        url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/chat_sessions?select=*&order=updated_at.desc&limit=30"
        resp = requests.get(url, headers=_supabase_headers(), timeout=4)
        if resp.status_code == 200:
            rows = resp.json()
            return {
                row["id"]: {
                    "id": row["id"],
                    "title": row.get("title") or "Cuộc trò chuyện",
                    "messages": row.get("messages") or [],
                    "updated_at": row.get("updated_at") or ""
                }
                for row in rows
            }
    except Exception:
        pass
    return {}

def save_session_to_cloud(session_obj):
    if not USE_SUPABASE:
        return
    try:
        url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/chat_sessions"
        payload = {
            "id": session_obj["id"],
            "title": session_obj["title"],
            "messages": session_obj["messages"],
            "updated_at": session_obj["updated_at"]
        }
        requests.post(
            url,
            headers=_supabase_headers(prefer="resolution=merge-duplicates"),
            json=payload,
            timeout=4
        )
    except Exception:
        pass

def delete_session_from_cloud(session_id):
    if not USE_SUPABASE:
        return
    try:
        url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/chat_sessions?id=eq.{session_id}"
        requests.delete(url, headers=_supabase_headers(), timeout=4)
    except Exception:
        pass

def create_new_session():
    new_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    st.session_state.sessions[new_id] = {
        "id": new_id,
        "title": "Cuộc trò chuyện mới",
        "messages": [],
        "updated_at": now_iso
    }
    st.session_state.current_session_id = new_id

if "sessions_loaded" not in st.session_state:
    st.session_state.sessions = fetch_all_sessions()
    st.session_state.sessions_loaded = True

if not st.session_state.sessions:
    create_new_session()
elif "current_session_id" not in st.session_state or st.session_state.current_session_id not in st.session_state.sessions:
    st.session_state.current_session_id = next(iter(st.session_state.sessions))

current_session = st.session_state.sessions[st.session_state.current_session_id]

# ==========================================
# 3. THANH ĐIỀU KHIỂN SIDEBAR
# ==========================================
st.sidebar.title("Lịch sử trò chuyện")

if st.sidebar.button("➕ Cuộc trò chuyện mới", use_container_width=True, type="primary"):
    create_new_session()
    st.rerun()

session_ids = list(st.session_state.sessions.keys())
for sid in session_ids:
    sess = st.session_state.sessions[sid]
    is_active = (sid == st.session_state.current_session_id)
    col_title, col_del = st.sidebar.columns([0.82, 0.18])
    label = f"💬 {sess['title']}" if is_active else sess["title"]
    if col_title.button(
        label,
        key=f"select_{sid}",
        use_container_width=True,
        type="secondary" if is_active else "tertiary"
    ):
        st.session_state.current_session_id = sid
        st.rerun()

    if col_del.button("🗑️", key=f"del_{sid}", help="Xóa cuộc trò chuyện này"):
        delete_session_from_cloud(sid)
        del st.session_state.sessions[sid]
        if not st.session_state.sessions:
            create_new_session()
        elif st.session_state.current_session_id == sid:
            st.session_state.current_session_id = next(iter(st.session_state.sessions))
        st.rerun()

if USE_SUPABASE:
    st.sidebar.caption("☁️ Đã bật đồng bộ lịch sử qua Supabase.")
else:
    st.sidebar.caption("💾 Đang lưu lịch sử tạm trong phiên trình duyệt.")

st.sidebar.divider()
st.sidebar.subheader("Cấu hình RAG")

SOURCE_MAP = {
    "Hướng dẫn chẩn đoán và điều trị bệnh": "huong_dan_chan_doan",
    "800 Bài thuốc tâm huyết của Danh Y": "800_danh_y",
    "Nam dược thần hiệu": "nam_duoc_than_hieu_pdf",
    "Những cây thuốc và vị thuốc VN": "nhung_cay_thuoc_va_vi_thuoc_viet_nam_vnras",
    "Toa thuốc Đông y cổ truyền VN": "toa_thuoc_dong_y_co_truyen_viet_nam"
}

selected_book_names = st.sidebar.multiselect(
    "Lọc nguồn sách tra cứu:",
    options=list(SOURCE_MAP.keys()),
    default=list(SOURCE_MAP.keys()),
    help="Chọn một hoặc nhiều cuốn sách bạn muốn tìm kiếm thông tin."
)

use_reranker = st.sidebar.toggle(
    "Bật Reranker (BGE-M3)",
    value=False,
    help="Tăng độ chính xác xếp hạng nhưng sẽ chạy chậm hơn trên CPU Cloud."
)

top_k = st.sidebar.slider("Số đoạn tài liệu lấy (Top K):", min_value=3, max_value=15, value=10)

# ==========================================
# 4. HÀM XỬ LÝ LLM ĐA PHƯƠNG THỨC & MULTI-QUERY RAG
# ==========================================
SYSTEM_PROMPT = """
Bạn là một chuyên gia Y học cổ truyền Việt Nam.
Nhiệm vụ của bạn là trả lời thắc mắc của người dùng dựa TRỰC TIẾP vào BỐI CẢNH TÀI LIỆU được cung cấp, TỆP ĐÍNH KÈM / GIỌNG NÓI (nếu có) và LỊCH SỬ TRÒ CHUYỆN.

Quy tắc bắt buộc:
1. Tuyệt đối không tự bịa đặt kiến thức bên ngoài BỐI CẢNH TÀI LIỆU. Nếu tài liệu hoàn toàn không nhắc tới chủ đề được hỏi, hãy trả lời rõ: "Tài liệu hiện tại không đề cập đến thông tin này".
2. Nếu tài liệu không có mục định nghĩa lý thuyết riêng cho vị thuốc/bài thuốc được hỏi, nhưng có ghi nhận vị thuốc/bài thuốc đó xuất hiện trong các phương thuốc hoặc phác đồ điều trị, hãy chủ động tổng hợp chi tiết công dụng, triệu chứng chủ trị, liều lượng và cách dùng từ các đoạn văn bản đó.
3. Với câu hỏi so sánh/phân biệt 2 đối tượng (A và B), hãy trình bày rõ thông tin tìm được của từng đối tượng dựa trên tài liệu; nếu chỉ tìm thấy thông tin của 1 đối tượng thì nêu rõ phần tìm thấy và thông báo đối tượng còn lại chưa có trong tài liệu.
4. Duy trì văn phong y khoa lịch sự, mạch lạc, rõ ràng.
"""

def call_gemini_with_retry(client, contents, config=None, fast_mode=False):
    models_to_try = (
        ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
        if fast_mode
        else ["gemini-2.5-flash", "gemini-3.5-flash-lite"]
    )
    for model_name in models_to_try:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config
                )
            except (errors.ServerError, errors.APIError) as e:
                code = getattr(e, "code", None)
                if code == 404:
                    break
                if code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise e
    return None

def prepare_search_queries(chat_history, user_text, audio_file, uploaded_files):
    """Tách câu hỏi thành 1-3 truy vấn con giàu từ khóa Y học cổ truyền để tăng độ phủ ChromaDB."""
    history_str = ""
    for msg in chat_history[-4:]:
        role = "Người dùng" if msg["role"] == "user" else "Chatbot"
        history_str += f"{role}: {msg['content']}\n"

    parts = []
    if audio_file:
        parts.append(
            types.Part.from_bytes(
                data=audio_file.getvalue(),
                mime_type=audio_file.type or "audio/wav"
            )
        )
    for f in uploaded_files:
        parts.append(
            types.Part.from_bytes(
                data=f.getvalue(),
                mime_type=f.type or "application/octet-stream"
            )
        )

    instruction = f"""Dựa vào Lịch sử trò chuyện, Câu hỏi văn bản, Giọng nói và Tệp đính kèm (nếu có), hãy thực hiện 2 việc:
1. Dòng đầu tiên bắt đầu bằng `TRANSCRIPT:` ghi lại ngắn gọn nội dung người dùng nói (nếu không có âm thanh thì để trống sau dấu hai chấm).
2. Dòng thứ hai bắt đầu bằng `QUERIES:` viết từ 1 đến 3 câu truy vấn tìm kiếm độc lập ngắn gọn, phân tách nhau bởi dấu `|`.
   - QUAN TRỌNG: Nếu câu hỏi so sánh hoặc hỏi về 2 vị thuốc/bài thuốc/chứng bệnh (ví dụ A và B), BẮT BUỘC phải tách thành 2 truy vấn riêng biệt cho A và B để không bị sót dữ liệu.
   - Tập trung vào từ khóa chuyên ngành: tên vị thuốc, bài thuốc, triệu chứng, cách dùng, liều lượng.

=== LỊCH SỬ TRÒ CHUYỆN ===
{history_str}

=== CÂU HỎI VĂN BẢN ===
{user_text}
"""
    parts.append(instruction)

    response = call_gemini_with_retry(
        client=client,
        contents=parts,
        config=types.GenerateContentConfig(temperature=0.1),
        fast_mode=True
    )

    transcript = ""
    queries = []
    if response and response.text:
        for line in response.text.strip().splitlines():
            if line.startswith("TRANSCRIPT:"):
                transcript = line.replace("TRANSCRIPT:", "").strip()
            elif line.startswith("QUERIES:"):
                raw_q = line.replace("QUERIES:", "").strip()
                queries = [q.strip() for q in raw_q.split("|") if q.strip()]

    if not queries:
        fallback = user_text.strip() or "y học cổ truyền bài thuốc"
        queries = [fallback]

    return queries[:3], transcript

def multi_search_and_rerank(queries, selected_sources, is_rerank_enabled, final_k):
    where_clause = None
    if len(selected_sources) == 1:
        where_clause = {"source": selected_sources[0]}
    elif len(selected_sources) > 1 and len(selected_sources) < len(SOURCE_MAP):
        where_clause = {"source": {"$in": selected_sources}}

    per_query_k = max(4, (final_k * 2) // len(queries)) if is_rerank_enabled else max(4, final_k // len(queries) + 2)

    query_buckets = []
    for q in queries:
        res = collection.query(
            query_texts=[q],
            n_results=per_query_k,
            where=where_clause
        )
        docs = res["documents"][0] if res["documents"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []
        query_buckets.append(list(zip(docs, metas)))

    # Trộn xen kẽ (Round-Robin) & lọc trùng để đảm bảo mọi vế câu hỏi đều có mặt
    merged_docs, merged_metas = [], []
    seen_keys = set()
    max_len = max((len(b) for b in query_buckets), default=0)

    for idx in range(max_len):
        for bucket in query_buckets:
            if idx < len(bucket):
                doc, meta = bucket[idx]
                dedup_key = (meta.get("source"), meta.get("page"), doc[:80])
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    merged_docs.append(doc)
                    merged_metas.append(meta)

    if not merged_docs:
        return [], []

    if not is_rerank_enabled:
        return merged_docs[:final_k], merged_metas[:final_k]

    reranker = load_reranker_model()
    combined_query = " ; ".join(queries)
    pairs = [[combined_query, doc] for doc in merged_docs]
    scores = reranker.predict(pairs)

    scored_results = list(zip(scores, merged_docs, merged_metas))
    scored_results.sort(key=lambda x: x[0], reverse=True)

    top_results = scored_results[:final_k]
    return [item[1] for item in top_results], [item[2] for item in top_results]

# ==========================================
# 5. GIAO DIỆN CHÍNH & XỬ LÝ HỘI THOẠI
# ==========================================
st.title("Chatbot Tra Cứu Y Học Cổ Truyền")
st.caption("Hệ thống RAG đa phương thức: Hỗ trợ văn bản, giọng nói và phân tích hình ảnh/PDF đơn thuốc.")

for message in current_session["messages"]:
    with st.chat_message(message["role"]):
        if message.get("attachments"):
            badges = "".join([f"<span class='attachment-badge'>📎 {att}</span>" for att in message["attachments"]])
            st.markdown(badges, unsafe_allow_html=True)
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Trích dẫn nguồn tài liệu"):
                for src in message["sources"]:
                    st.markdown(
                        f"<div class='source-card'><b> Sách:</b> {src['source']}<br>"
                        f"<b> Trang:</b> {src['page']}<br><i>{src['content']}</i></div>",
                        unsafe_allow_html=True
                    )

prompt_input = st.chat_input(
    "Nhập câu hỏi, đính kèm ảnh/PDF đơn thuốc hoặc bấm micro để nói...",
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "pdf"],
    accept_audio=True
)

if prompt_input:
    user_text = (prompt_input.text or "").strip()
    uploaded_files = list(prompt_input.files or [])
    recorded_audio = prompt_input.audio

    if not user_text and not uploaded_files and not recorded_audio:
        st.stop()

    selected_sources_keys = [SOURCE_MAP[name] for name in selected_book_names]
    if not selected_sources_keys:
        st.warning("Bạn hãy chọn ít nhất 1 cuốn sách trong sidebar để tra cứu!")
        st.stop()

    attachment_labels = [f.name for f in uploaded_files]
    if recorded_audio:
        attachment_labels.append("Tin nhắn giọng nói")

    with st.chat_message("assistant"):
        with st.status("Đang phân tích nội dung & truy vấn đa luồng CSDL...", expanded=False) as status:
            search_queries, audio_transcript = prepare_search_queries(
                chat_history=current_session["messages"],
                user_text=user_text,
                audio_file=recorded_audio,
                uploaded_files=uploaded_files
            )

            display_user_text = user_text
            if not display_user_text and audio_transcript:
                display_user_text = f"🎙️ *{audio_transcript}*"
            elif not display_user_text and uploaded_files:
                display_user_text = "Hãy phân tích tệp đính kèm và đối chiếu với tài liệu Y học cổ truyền."

            st.write(f"Truy vấn tìm kiếm: {' | '.join(search_queries)}")

            docs, metas = multi_search_and_rerank(
                queries=search_queries,
                selected_sources=selected_sources_keys,
                is_rerank_enabled=use_reranker,
                final_k=top_k
            )

            context_blocks = [f"[Nguồn: {m['source']} | Trang: {m['page']}]\n{d}" for d, m in zip(docs, metas)]
            context_str = "\n\n---\n\n".join(context_blocks)

            history_str = ""
            for msg in current_session["messages"][-4:]:
                role = "Người dùng" if msg["role"] == "user" else "Chatbot"
                history_str += f"{role}: {msg['content']}\n"

            final_prompt = f"""=== BỐI CẢNH TÀI LIỆU KHÔI PHỤC ===
{context_str}

=== LỊCH SỬ TRÒ CHUYỆN ===
{history_str}

=== YÊU CẦU MỚI CỦA NGƯỜI DÙNG ===
{user_text if user_text else "Hãy lắng nghe giọng nói / đọc tệp đính kèm và trả lời dựa trên bối cảnh tài liệu trên."}
"""

            multimodal_contents = []
            if recorded_audio:
                multimodal_contents.append(
                    types.Part.from_bytes(
                        data=recorded_audio.getvalue(),
                        mime_type=recorded_audio.type or "audio/wav"
                    )
                )
            for f in uploaded_files:
                multimodal_contents.append(
                    types.Part.from_bytes(
                        data=f.getvalue(),
                        mime_type=f.type or "application/octet-stream"
                    )
                )
            multimodal_contents.append(final_prompt)

            response = call_gemini_with_retry(
                client=client,
                contents=multimodal_contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2
                ),
                fast_mode=False
            )

            if not response or not response.text:
                status.update(label="Máy chủ AI hiện đang quá tải!", state="error")
                st.warning("Máy chủ Gemini đang bận trong giây lát. Bạn vui lòng thử gửi lại nhé!")
                st.stop()

            answer_text = response.text.strip()
            status.update(label="Đã hoàn tất câu trả lời!", state="complete")

    if not current_session["messages"]:
        raw_title = (user_text or audio_transcript or (uploaded_files[0].name if uploaded_files else "Hội thoại mới"))
        current_session["title"] = (raw_title[:32] + "...") if len(raw_title) > 32 else raw_title

    current_session["messages"].append({
        "role": "user",
        "content": display_user_text,
        "attachments": attachment_labels
    })

    sources_data = []
    if docs:
        for doc, meta in zip(docs, metas):
            sources_data.append({
                "source": meta["source"],
                "page": meta["page"],
                "content": doc[:200] + "..."
            })

    current_session["messages"].append({
        "role": "assistant",
        "content": answer_text,
        "sources": sources_data
    })
    current_session["updated_at"] = datetime.now(timezone.utc).isoformat()

    save_session_to_cloud(current_session)
    st.rerun()
