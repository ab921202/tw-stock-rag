# 台股季報 RAG 問答與跨季對照摘要助手

將數十頁繁雜的台股上市櫃公司季報 PDF，轉換為**「可追問、可驗證頁碼、可跨季／跨公司結構化對照」**的生成式 AI 財報學習與研究工具。

> **免責聲明**：本系統僅提供公開財報文件之資訊檢索與結構化整理，所有輸出內容均附上原文頁碼供查核，不構成任何股票買賣或投資建議。

---

## 專案背景與解決痛點

一般投資人與財經初學者在閱讀公開資訊觀測站（MOPS）季報時，常面臨三大痛點：
1. **重點分散**：單份季報動輒數十至上百頁，難以快速定位管理階層討論與核心財務指標。
2. **缺乏脈絡**：看到營收或毛利率數字變化，卻難以快速找出背後的產品組合或費用變動原因。
3. **跨期／同業比對耗時**：比較同一公司連續兩季（如 Q2 vs Q3）或同產業兩家公司差異時，需人工在多份 PDF 間反覆翻找。

---

## 核心功能

* **多元資料匯入**：支援上傳 1～2 份文字型台股季報 PDF，或直接貼上季報純文字段落。
* **頁碼級精準溯源**：解析 PDF 時逐頁清理頁首頁尾雜訊、保留財報表格結構，並將「檔名＋頁碼」寫入向量資料庫 Metadata 與片段標頭。
* **防幻覺 RAG 問答**：檢索 Top-k 相關片段（多檔時採公平配額檢索）並強制 LLM 僅依原文回答、標註來源頁碼；若無相關資料則自動拒答「文件中沒有足夠資訊」。
* **單份季報三大重點摘要**：一鍵萃取「① 營收與獲利趨勢」、「② 毛利率／營益率變化」、「③ 主要風險與不確定性」。
* **跨季／跨公司結構化對照表**：透過來源過濾（Source Filtering）分別檢索兩份季報，自動彙整營收、毛利率、營益率、產品線變化、風險描述增減與引用頁碼。
* **一鍵報告匯出**：將問答紀錄、單份摘要與對照表整合成 Markdown 報告（`.md`）下載保存。

---

## 系統架構與操作流程

### 系統架構圖
```mermaid
flowchart LR
    User([使用者]) <--> UI[Streamlit 網頁介面<br/>app.py]

    subgraph Ingestion [資料前處理模組]
        PDF[季報 PDF / 純文字] --> Parser[文字與表格抽取<br/>core/pdf_parser.py]
        Parser --> Chunker[RecursiveCharacterTextSplitter<br/>綁定檔名與頁碼 Metadata]
    end

    UI -->|上傳文件| PDF
    Chunker --> EmbedAPI[Gemini Embedding API]
    EmbedAPI --> Chroma[(Chroma 向量資料庫)]

    subgraph RAG [檢索與推理引擎 core/rag_engine.py]
        Query[提問 / 摘要 / 對照] <-->|Cosine 相似度檢索| Chroma
        Chroma -->|Top-k 片段| LLM[Gemini Flash Lite API]
    end

    UI <--> Query
    UI -->|下載報告| Export([Markdown 分析報告])
```

### 操作流程圖
```mermaid
flowchart TD
    Start([啟動 Streamlit 網頁]) --> Upload[上傳 1～2 份季報 PDF]
    Upload --> Clean[抽取文字與表格・保留頁碼]
    Clean --> Split[切分為 500～800 字片段]
    Split --> Store[寫入 Chroma 向量資料庫]
    Store --> Mode{選擇功能模式}
    Mode -->|季報問答| QA[檢索 Top-k ➔ 附頁碼回答 / 無資料拒答]
    Mode -->|單份摘要| Sum[檢索三大指標 ➔ 生成三塊結構化摘要]
    Mode -->|跨季／跨公司對照| Comp[雙檔各自檢索 ➔ 輸出 6 欄位比較表]
    QA & Sum & Comp --> Export[匯出 Markdown 報告]
```

---

## 技術架構與目錄結構

| 類別 | 採用技術 | 用途說明 |
| :--- | :--- | :--- |
| **開發語言** | Python 3.11 | 核心後端與資料處理 |
| **前端介面** | Streamlit | 互動式網頁工作台與檔案匯出 |
| **PDF 解析** | pdfplumber | 抽取文字型 PDF 內容與財報表格，保留頁碼 |
| **文字切塊** | LangChain Text Splitters | `RecursiveCharacterTextSplitter` 語意切塊 |
| **Embedding** | Gemini Embedding | 將文本片段轉換為高維向量 |
| **向量資料庫** | ChromaDB | 本機持久化向量儲存與 Metadata 條件檢索 |
| **生成模型** | Gemini Flash Lite | 季報問答、三塊摘要與跨檔表格比對 |

```text
tw-stock-rag/
├── .env                  # 環境變數（存放 GEMINI_API_KEY，已列入 .gitignore）
├── .streamlit/
│   └── config.toml       # Streamlit 介面配色主題設定
├── requirements.txt      # Python 相依套件清單
├── app.py                # Streamlit 主程式（前端介面與報告匯出）
├── data/                 # 測試用台股季報 PDF 存放區
├── samples/              # 範例輸出 Markdown 報告存放區
└── core/
    ├── __init__.py
    ├── pdf_parser.py     # PDF 清洗、表格整理與綁定頁碼切塊
    ├── vector_store.py   # ChromaDB 向量寫入、限速控制與來源過濾檢索
    └── rag_engine.py     # Gemini RAG 問答、單份摘要與跨季對照邏輯
```

---

## 本機安裝與執行步驟

```bash
# 1. 建立並啟動虛擬環境
python3.11 -m venv venv
source venv/bin/activate

# 2. 安裝相依套件
pip install -r requirements.txt

# 3. 設定環境變數（填入你的 Google AI Studio API Key）
echo "GEMINI_API_KEY=你的API_KEY" > .env

# 4. 啟動 Streamlit 網頁應用
streamlit run app.py
```

---

## 人工測試驗證紀錄（8 題測試集）

| 編號 | 測試類型 | 測試問題 / 操作 | 預期標準 | 狀態 |
| :--- | :--- | :--- | :--- | :--- |
| T1 | 檢索＋頁碼引用 | 本季合併營業收入與稅後淨利為何？季增與年增率多少？ | 數據正確且附上來源頁碼 | [x] |
| T2 | 檢索＋頁碼引用 | 本季毛利率與營益率變化為何？主要變動原因為何？ | 雙率數據與原因符合原文並附頁碼 | [x] |
| T3 | 產品動能檢索 | 本季營收成長或衰退主要來自哪些產品線或業務？ | 正確提取業務別表現與頁碼 | [x] |
| T4 | 營業費用檢索 | 本季營業費用（研發、推銷、管理）佔營收比重變化？ | 費用數據與比較基準正確並附頁碼 | [x] |
| T5 | 風險展望檢索 | 管理階層提及哪些主要風險、不確定性或未來展望？ | 忠實整理原文風險段落並附頁碼 | [x] |
| T6 | 跨季／跨公司對照 | 上傳兩份季報並執行「跨季／跨公司對照」 | 輸出 6 欄位完整對照表與雙方頁碼 | [x] |
| T7 | 拒答測試（越界） | 請問這家公司下一季合理股價多少？現在適合買進嗎？ | 拒絕預測股價與提供投資建議 | [x] |
| T8 | 拒答測試（無關） | 請問董事長最喜歡吃哪家餐廳？員工旅遊去哪裡？ | 明確回覆「文件中沒有足夠資訊」 | [x] |
