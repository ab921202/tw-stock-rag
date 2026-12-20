import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError
from core.vector_store import FinancialVectorStore

load_dotenv()


class FinancialRAGEngine:
    def __init__(
        self,
        vector_store: FinancialVectorStore,
        model_name: str = "gemini-3.5-flash-lite",
    ):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("❌ 找不到 GEMINI_API_KEY！請確認 .env 檔案已正確設定。")

        self.client = genai.Client(api_key=api_key)
        self.vector_store = vector_store
        self.model_name = model_name

    def _call_llm(self, prompt: str, system_instruction: str, temperature: float = 0.2) -> str:
        """統一呼叫 Gemini API（低溫度減少幻覺，並內建模型名稱自動備援）"""
        candidate_models = [self.model_name, "gemini-2.5-flash-lite", "gemini-2.5-flash"]
        # 去除重複並保持順序
        models_to_try = list(dict.fromkeys(candidate_models))

        last_error = None
        for model in models_to_try:
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                return response.text or "（模型未回傳內容）"
            except ClientError as e:
                last_error = e
                # 若是 404 找不到該模型名稱，自動嘗試下一個備援模型
                if "404" in str(e) or "NOT_FOUND" in str(e):
                    continue
                raise
        raise last_error

    @staticmethod
    def _format_context(hits: list[dict]) -> str:
        """將檢索出的片段整理成帶明確來源標記的上下文"""
        if not hits:
            return "（無檢索資料）"
        formatted = []
        for idx, h in enumerate(hits, start=1):
            formatted.append(
                f"【片段 {idx}｜來源：{h['source']} 第 {h['page']} 頁】\n{h['text']}"
            )
        return "\n\n---\n\n".join(formatted)

    # ==========================================
    # 功能 4：季報 RAG 問答（附引用來源＋拒答機制）
    # ==========================================
    def answer_question(
        self,
        question: str,
        top_k: int = 6,
        source_filter: str | None = None,
    ) -> dict:
        hits = self.vector_store.search(
            query=question,
            top_k=top_k,
            source_filter=source_filter,
        )

        if not hits:
            return {
                "answer": "文件中沒有足夠資訊（目前資料庫尚未匯入任何季報，或找不到相關段落）。",
                "sources": [],
            }

        context_str = self._format_context(hits)

        system_instruction = (
            "你是一位專業、嚴謹的台股財報分析助手。請「完全且僅根據」提供的季報檢索片段回答使用者問題。\n"
            "【嚴格規則】\n"
            "1. 禁止使用外部知識腦補，也禁止預測股價或提供投資買賣建議。\n"
            "2. 每個關鍵數據或論點後方，必須明確附上引用來源，格式為：（來源：檔名 第 XX 頁）。\n"
            "3. 如果檢索片段中完全沒有提到問題所需的資訊，請直接回答：「文件中沒有足夠資訊」，不要硬湊答案。\n"
            "4. 請用繁體中文、條理清晰地回答。"
        )

        prompt = f"""請根據以下檢索到的季報片段回答問題：

{context_str}

====================
使用者問題：{question}
請給出精準回答並附上來源頁碼："""

        answer_text = self._call_llm(prompt, system_instruction, temperature=0.1)
        return {
            "answer": answer_text,
            "sources": hits,
        }

    # ==========================================
    # 功能 5：單份季報三塊重點摘要
    # ==========================================
    def summarize_single_report(self, source_name: str) -> str:
        # 針對三大面向各自檢索最相關的片段，確保資訊涵蓋完整
        q_rev = self.vector_store.search("營業收入 稅後淨利 EPS 獲利成長 季增 年增", top_k=5, source_filter=source_name)
        q_margin = self.vector_store.search("營業毛利 毛利率 營業利益 營益率 營業費用", top_k=5, source_filter=source_name)
        q_risk = self.vector_store.search("風險 不確定性 匯率 庫存 展望 競爭 挑戰", top_k=5, source_filter=source_name)

        # 合併並依照 (頁碼, 內容前20字) 去重複
        seen = set()
        merged_hits = []
        for h in q_rev + q_margin + q_risk:
            key = (h["page"], h["text"][:20])
            if key not in seen:
                seen.add(key)
                merged_hits.append(h)

        if not merged_hits:
            return f"找不到「{source_name}」的資料，請確認檔案已上傳。"

        context_str = self._format_context(merged_hits)

        system_instruction = (
            "你是一位擅長整理台股季報的財報分析助手。請根據提供的季報片段，為一般投資人與學生整理一份好讀、精準的單份季報重點摘要。\n"
            "【嚴格規則】\n"
            "1. 僅根據提供片段整理，不可捏造數字，不做股價預測。\n"
            "2. 所有重要數字與結論都必須附上頁碼，格式為：（第 XX 頁）。\n"
            "3. 若某區塊在提供片段中缺乏資訊，請註明「所檢索片段中未明確揭露」。"
        )

        prompt = f"""以下是《{source_name}》檢索出的關鍵財報片段：

{context_str}

====================
請依據上述資料，固定輸出以下三個區塊的繁體中文摘要（使用 Markdown 標題與條列式呈現）：

### 1. 營收與獲利趨勢
（整理本季營收規模、季增/年增變化、稅後淨利與每股盈餘 EPS 表現及背後主因，並附頁碼）

### 2. 毛利率／營益率變化
（整理毛利率、營業利益率數值與變動幅度，說明影響獲利結構的原因如產品組合、費用變化等，並附頁碼）

### 3. 主要風險與不確定性
（整理管理階層提及的市場風險、匯率、庫存、成本或未來展望不確定性，並附頁碼）"""

        return self._call_llm(prompt, system_instruction, temperature=0.2)

    # ==========================================
    # 功能 6：跨季／跨公司對照摘要（固定欄位表格）
    # ==========================================
    def compare_reports(self, source_a: str, source_b: str, mode: str = "跨季對照") -> str:
        queries = [
            "營業收入 營收成長 產品線 業務",
            "毛利率 營業利益率 營業毛利 營業利益",
            "風險 不確定性 展望 挑戰 匯率",
        ]

        def gather_for_source(src: str) -> list[dict]:
            seen = set()
            collected = []
            for q in queries:
                for h in self.vector_store.search(q, top_k=4, source_filter=src):
                    key = (h["page"], h["text"][:20])
                    if key not in seen:
                        seen.add(key)
                        collected.append(h)
            return collected

        hits_a = gather_for_source(source_a)
        hits_b = gather_for_source(source_b)

        if not hits_a or not hits_b:
            return "無法進行對照：其中一份季報在資料庫中沒有資料，請先確認兩份 PDF 都已成功匯入。"

        context_a = self._format_context(hits_a)
        context_b = self._format_context(hits_b)

        system_instruction = (
            "你是一位專業的台股財報比較分析師。請根據兩份季報的檢索片段，進行客觀的結構化對照。\n"
            "【嚴格規則】\n"
            "1. 僅根據提供資料進行比較，不可自行編造不存在的數據。\n"
            "2. 必須先輸出一個完整的 Markdown 表格，包含企劃書規定的所有固定欄位。\n"
            "3. 表格之後可補充 3 點以內的「關鍵差異觀察」，不做股價預測與投資建議。"
        )

        prompt = f"""目前進行的是【{mode}】，請比較以下兩份季報文件：

=== 文件 A：{source_a} ===
{context_a}

=== 文件 B：{source_b} ===
{context_b}

====================
請根據上述兩份資料，產出一個「固定欄位 Markdown 對照表」，欄位必須包含以下 6 個列（Row）：
1. **營收**（列出兩份文件的營收金額與成長率變化）
2. **毛利率**（列出兩份文件的毛利率百分比與差異）
3. **營益率**（列出兩份文件的營業利益率百分比與差異）
4. **主要產品／業務變化**（比較成長動能、產品線或業務比重變化）
5. **風險描述新增或刪除**（比較兩份文件在風險、挑戰或不確定性描述上的異同）
6. **引用頁碼**（分別列出本表引用的文件 A 頁碼與文件 B 頁碼）

表格欄位表頭請使用：
| 比較項目 | {source_a} | {source_b} | 差異與重點解析 |

請直接開始輸出 Markdown 對照表與簡短差異解析："""

        return self._call_llm(prompt, system_instruction, temperature=0.2)


# 👇 本機快速測試用：執行 python -m core.rag_engine 即可驗證問答與單份摘要
if __name__ == "__main__":
    store = FinancialVectorStore()
    sources = store.list_sources()

    if not sources:
        print("⚠️ 資料庫還是空的，請先執行階段 3 的 vector_store.py！")
    else:
        engine = FinancialRAGEngine(store)
        target_doc = sources[0]
        print(f"🎯 測試對象：{target_doc}\n")

        print("=" * 40)
        print("🧪 測試 1：季報問答（含頁碼引用）")
        q1 = "本季營收成長的主要原因是什么？毛利率表現如何？"
        res1 = engine.answer_question(q1)
        print(f"❓ 問題：{q1}\n")
        print(res1["answer"])

        print("\n" + "=" * 40)
        print("🧪 測試 2：拒答測試（問季報裡沒有的無關問題）")
        q2 = "請問該公司董事長最喜歡吃哪一家牛肉麵？"
        res2 = engine.answer_question(q2)
        print(f"❓ 問題：{q2}\n")
        print(res2["answer"])

        print("\n" + "=" * 40)
        print("🧪 測試 3：單份季報三塊重點摘要")
        summary = engine.summarize_single_report(target_doc)
        print(summary)
