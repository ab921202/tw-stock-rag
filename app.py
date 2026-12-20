from datetime import datetime
import streamlit as st
from core.pdf_parser import parse_pdf_to_chunks, parse_raw_text_to_chunks
from core.vector_store import FinancialVectorStore
from core.rag_engine import FinancialRAGEngine

# 1. 網頁基本設定
st.set_page_config(
    page_title="台股季報檢索與跨季對照工作台",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. 注入客製化 CSS（財經紙本期刊 × 研究員工作台風格，去除 AI 公版感）
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Noto+Sans+TC:wght@400;500;700&family=Noto+Serif+TC:wght@600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1C1917;
    }

    /* 隱藏預設右上角與底部雜訊 */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3.5rem;
        max-width: 1140px;
    }

    /* 報刊式刊頭設計 */
    .editorial-header {
        border-top: 2.5px solid #1C1917;
        border-bottom: 1px solid #CFC9BE;
        padding: 1.25rem 0 1.15rem 0;
        margin-bottom: 1.2rem;
    }
    .editorial-kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: #1B4332;
        margin-bottom: 0.4rem;
    }
    .editorial-title {
        font-family: 'Noto Serif TC', serif;
        font-size: 1.95rem;
        font-weight: 700;
        color: #1C1917;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.2px;
    }
    .editorial-desc {
        font-size: 0.94rem;
        color: #57534E;
        margin: 0;
        line-height: 1.5;
    }

    /* 精簡數據摘要列 */
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 2rem;
        padding: 0.75rem 1.1rem;
        background-color: #EFECE6;
        border: 1px solid #DCD6CB;
        border-radius: 4px;
        margin-bottom: 1.4rem;
        font-size: 0.86rem;
    }
    .meta-item {
        display: flex;
        align-items: baseline;
        gap: 0.5rem;
    }
    .meta-label {
        color: #57534E;
    }
    .meta-val {
        font-family: 'IBM Plex Mono', 'Noto Sans TC', monospace;
        font-weight: 600;
        color: #1C1917;
    }

    /* 分頁標籤：簡潔底線切換風格 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid #D6D0C4;
        background-color: transparent;
        padding: 0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        padding: 0 4px;
        font-weight: 500;
        font-size: 0.95rem;
        color: #78716C;
        background-color: transparent;
        border-bottom: 2px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #1B4332 !important;
        font-weight: 700;
        border-bottom: 2.5px solid #1B4332 !important;
        background-color: transparent !important;
    }

    /* 經典會計財報表格樣式（上下粗線＋暖灰表頭） */
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 1.1rem 0;
        font-size: 0.91rem;
        border-top: 2px solid #1C1917;
        border-bottom: 2px solid #1C1917;
        background-color: #FFFFFF;
    }
    thead tr th {
        background-color: #EFECE6 !important;
        color: #1C1917 !important;
        font-weight: 700;
        text-align: left;
        padding: 10px 12px;
        border-bottom: 1.5px solid #1C1917;
    }
    tbody tr td {
        padding: 10px 12px;
        border-bottom: 1px solid #E5E0D8;
        color: #292524;
        line-height: 1.6;
        vertical-align: top;
    }
    tbody tr:hover {
        background-color: #FAF9F5;
    }

    /* 按鈕微調：方正俐落 */
    .stButton > button {
        border-radius: 4px;
        font-weight: 500;
        transition: all 0.15s ease;
    }

    /* 側邊欄與主畫面區隔 */
    section[data-testid="stSidebar"] {
        background-color: #EFECE6;
        border-right: 1px solid #DCD6CB;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# 3. 初始化系統元件
@st.cache_resource
def init_rag_system():
    store = FinancialVectorStore()
    engine = FinancialRAGEngine(store)
    return store, engine


try:
    vector_store, rag_engine = init_rag_system()
except Exception as e:
    st.error(f"系統初始化失敗，請檢查 `.env` 設定：{e}")
    st.stop()

# 初始化 Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "single_summaries" not in st.session_state:
    st.session_state.single_summaries = {}
if "comparisons" not in st.session_state:
    st.session_state.comparisons = []


def build_export_markdown() -> str:
    """將所有問答、單份摘要與跨季對照表整合成一份可下載的 Markdown 報告"""
    lines = [
        "# 台股季報檢索與跨季對照分析報告",
        f"- 匯出時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 聲明：本報告僅供財報閱讀與資訊整理使用，不構成任何投資建議。\n",
    ]

    if st.session_state.chat_history:
        lines.append("## 一、季報問答紀錄\n")
        for idx, item in enumerate(st.session_state.chat_history, start=1):
            lines.append(f"### Q{idx}：{item['question']}")
            lines.append(f"**分析整理：**\n{item['answer']}\n")

    if st.session_state.single_summaries:
        lines.append("## 二、單份季報重點摘要\n")
        for doc_name, summary_md in st.session_state.single_summaries.items():
            lines.append(f"### {doc_name}")
            lines.append(f"{summary_md}\n")

    if st.session_state.comparisons:
        lines.append("## 三、跨季／跨公司對照表\n")
        for comp in st.session_state.comparisons:
            lines.append(f"### {comp['title']}")
            lines.append(f"{comp['table_md']}\n")

    if len(lines) == 3:
        lines.append("（目前尚未產生任何問答、摘要或對照紀錄）")

    return "\n".join(lines)


# ==========================================
# 左側邊欄：季報匯入、資料庫管理與結果匯出
# ==========================================
with st.sidebar:
    st.markdown("#### 季報資料來源")
    st.caption("支援公開資訊觀測站文字型 PDF 或純文字節錄")

    input_mode = st.radio(
        "資料輸入模式",
        ["上傳季報 PDF（1～2 份）", "貼上季報文字段落"],
        label_visibility="collapsed",
    )

    if input_mode == "上傳季報 PDF（1～2 份）":
        uploaded_files = st.file_uploader(
            "選擇 PDF 檔案",
            type=["pdf"],
            accept_multiple_files=True,
            help="建議上傳 1～2 份季報（例如同公司連續兩季，或同產業兩家公司同一季）",
        )

        if uploaded_files:
            if len(uploaded_files) > 2:
                st.warning("一次最多處理 2 份季報，目前僅取前 2 份。")
                uploaded_files = uploaded_files[:2]

            if st.button("解析並建立索引", type="primary", use_container_width=True):
                any_imported = False
                for file in uploaded_files:
                    with st.spinner(f"正在解析《{file.name}》..."):
                        chunks = parse_pdf_to_chunks(file, filename=file.name)
                        if not chunks:
                            st.error(f"《{file.name}》無法抽取文字，請確認非純圖片掃描檔。")
                        else:
                            if "(cid:" in chunks[0]["text"]:
                                st.warning(f"⚠️ 《{file.name}》偵測到特殊字型編碼，部分文字可能無法辨識。")
                            count = vector_store.add_chunks(chunks)
                            st.success(f"《{file.name}》已匯入（{count} 片段）")
                            any_imported = True
                if any_imported:
                    st.rerun()
    else:
        custom_title = st.text_input("文件標籤名稱", value="2330_2026Q3_節錄")
        pasted_text = st.text_area("季報文字內容", height=140, placeholder="貼上損益表、營運報告或風險段落...")
        if st.button("匯入文字片段", type="primary", use_container_width=True):
            if pasted_text.strip():
                with st.spinner("正在切塊並建立索引..."):
                    chunks = parse_raw_text_to_chunks(pasted_text, source_name=custom_title.strip() or "手動貼上季報")
                    count = vector_store.add_chunks(chunks)
                    st.success(f"已匯入 {count} 個片段")
                st.rerun()
            else:
                st.warning("請先貼上文字內容。")

    st.divider()

    # 已入庫文件清單
    stored_sources = vector_store.list_sources()
    st.markdown(f"#### 已載入季報（{len(stored_sources)}）")

    if stored_sources:
        for src in stored_sources:
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"`{src}`")
            if c2.button("✕", key=f"del_{src}", help=f"移除 {src}"):
                vector_store.delete_source(src)
                st.rerun()

        if st.button("清空所有資料", use_container_width=True):
            vector_store.clear_all()
            st.rerun()
    else:
        st.caption("目前尚無文件，請從上方匯入 PDF。")

    st.divider()

    # 結果匯出
    st.markdown("#### 匯出研究紀錄")
    export_content = build_export_markdown()
    st.download_button(
        label="下載 Markdown 報告 (.md)",
        data=export_content,
        file_name=f"台股季報分析報告_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
        mime="text/markdown",
        use_container_width=True,
    )


# ==========================================
# 主畫面：刊頭 ＋ 精簡狀態列
# ==========================================
st.markdown(
    """
    <div class="editorial-header">
        <div class="editorial-kicker">QUARTERLY FINANCIAL REPORT RESEARCH WORKSPACE</div>
        <div class="editorial-title">台股季報檢索與跨季對照助手</div>
        <p class="editorial-desc">
            針對公開資訊觀測站季報進行段落檢索、頁碼溯源問答與跨季／同業結構化比較（僅供資訊整理，非投資建議）
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

total_chunks = vector_store.collection.count()
st.markdown(
    f"""
    <div class="meta-strip">
        <div class="meta-item">
            <span class="meta-label">已入庫文件：</span>
            <span class="meta-val">{len(stored_sources)} 份</span>
        </div>
        <div class="meta-item">
            <span class="meta-label">索引片段數：</span>
            <span class="meta-val">{total_chunks} chunks</span>
        </div>
        <div class="meta-item">
            <span class="meta-label">檢索模式：</span>
            <span class="meta-val">Chroma Cosine + 頁碼 Metadata 溯源</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 三大功能分頁 Tabs
# ==========================================
tab_qa, tab_summary, tab_compare = st.tabs(
    ["季報檢索問答", "單份季報重點摘要", "跨季／跨公司對照表"]
)

# ------------------------------------------
# 分頁 1：季報 RAG 問答
# ------------------------------------------
with tab_qa:
    if not stored_sources:
        st.info("請先從左側邊欄匯入至少 1 份季報 PDF，即可開始提問。")
    else:
        col_filter, col_topk = st.columns([3, 1])
        with col_filter:
            filter_options = ["全部已匯入季報"] + stored_sources
            selected_filter = st.selectbox("檢索範圍", filter_options)
        with col_topk:
            top_k = st.slider("參考片段數 (Top-k)", min_value=3, max_value=10, value=6)

        st.caption("快速測試問題：")
        q_col1, q_col2, q_col3 = st.columns(3)
        preset_q = None
        if q_col1.button("本季營收與毛利率表現如何？", use_container_width=True):
            preset_q = "本季營業收入、毛利率與營業利益率的表現與變化為何？"
        if q_col2.button("成長動能來自哪些產品線？", use_container_width=True):
            preset_q = "本季營收成長或衰退的主要動能來自哪些產品線或業務？"
        if q_col3.button("管理階層提到哪些主要風險？", use_container_width=True):
            preset_q = "報告中管理階層提到哪些主要風險、挑戰或未來展望不確定性？"

        st.write("")

        # 顯示歷史對話紀錄
        for msg in st.session_state.chat_history:
            with st.chat_message("user"):
                st.markdown(msg["question"])
            with st.chat_message("assistant"):
                st.markdown(msg["answer"])
                if msg.get("sources"):
                    with st.expander("查看引用來源與原始段落"):
                        for i, s in enumerate(msg["sources"], start=1):
                            st.markdown(f"**片段 {i}｜`{s['source']}` 第 `{s['page']}` 頁（相似度：{s['score']}）**")
                            st.text(s["text"])
                            if i < len(msg["sources"]):
                                st.divider()

        typed_q = st.chat_input("輸入財報問題，例如：本季營業費用佔營收比重是多少？")
        active_question = preset_q or typed_q

        if active_question:
            with st.chat_message("user"):
                st.markdown(active_question)

            src_filter = None if selected_filter == "全部已匯入季報" else selected_filter

            with st.chat_message("assistant"):
                with st.spinner("檢索季報段落中..."):
                    result = rag_engine.answer_question(
                        question=active_question,
                        top_k=top_k,
                        source_filter=src_filter,
                    )
                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("查看引用來源與原始段落"):
                            for i, s in enumerate(result["sources"], start=1):
                                st.markdown(f"**片段 {i}｜`{s['source']}` 第 `{s['page']}` 頁（相似度：{s['score']}）**")
                                st.text(s["text"])
                                if i < len(result["sources"]):
                                    st.divider()

            st.session_state.chat_history.append(
                {
                    "question": active_question,
                    "answer": result["answer"],
                    "sources": result["sources"],
                }
            )

# ------------------------------------------
# 分頁 2：單份季報三塊重點摘要
# ------------------------------------------
with tab_summary:
    st.markdown("#### 單份季報三塊核心摘要")
    st.caption("自動提取 ① 營收與獲利趨勢、② 毛利率／營益率變化、③ 主要風險與不確定性，所有數據均附原文頁碼。")

    if not stored_sources:
        st.info("請先從左側邊欄匯入季報 PDF。")
    else:
        s_col1, s_col2 = st.columns([3, 1])
        with s_col1:
            target_doc = st.selectbox("選擇要分析的季報", stored_sources, key="summary_doc_select", label_visibility="collapsed")
        with s_col2:
            run_summary = st.button("生成重點摘要", type="primary", use_container_width=True)

        if run_summary:
            with st.spinner(f"正在整理《{target_doc}》摘要..."):
                summary_output = rag_engine.summarize_single_report(target_doc)
                st.session_state.single_summaries[target_doc] = summary_output

        if target_doc in st.session_state.single_summaries:
            st.divider()
            st.markdown(f"### {target_doc} — 重點摘要")
            st.markdown(st.session_state.single_summaries[target_doc])

# ------------------------------------------
# 分頁 3：跨季／跨公司對照表
# ------------------------------------------
with tab_compare:
    st.markdown("#### 跨季／跨公司結構化對照")
    st.caption("分別檢索兩份季報的財務與風險段落，彙整營收、雙率（毛利率／營益率）、產品變化與風險增減對照表。")

    if len(stored_sources) < 2:
        st.info("目前知識庫僅有 1 份季報。請從左側邊欄再匯入第 2 份季報（例如上一季報告，或同業另一家公司報告），即可進行對照。")
    else:
        compare_mode = st.radio(
            "對照模式",
            ["跨季對照（同一公司連續兩季）", "跨公司對照（同產業兩家公司同一季）"],
            horizontal=True,
        )

        col_a, col_b, col_btn = st.columns([2, 2, 1])
        with col_a:
            doc_a = st.selectbox("文件 A（基準季／公司 A）", stored_sources, index=0)
        with col_b:
            default_b = 1 if len(stored_sources) > 1 else 0
            doc_b = st.selectbox("文件 B（比較季／公司 B）", stored_sources, index=default_b)
        with col_btn:
            st.write("")
            st.write("")
            run_compare = st.button("執行對照", type="primary", use_container_width=True)

        if run_compare:
            if doc_a == doc_b:
                st.warning("請選擇兩份不同的季報進行對照。")
            else:
                with st.spinner(f"正在比對《{doc_a}》與《{doc_b}》..."):
                    table_output = rag_engine.compare_reports(doc_a, doc_b, mode=compare_mode)
                    title = f"{compare_mode}：{doc_a} vs {doc_b}"
                    st.session_state.comparisons.append(
                        {"title": title, "table_md": table_output}
                    )

        if st.session_state.comparisons:
            latest_comp = st.session_state.comparisons[-1]
            st.divider()
            st.markdown(f"### {latest_comp['title']}")
            st.markdown(latest_comp["table_md"])
