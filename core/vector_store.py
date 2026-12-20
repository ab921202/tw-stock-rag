import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError
import chromadb

# 載入 .env 裡的 GEMINI_API_KEY
load_dotenv()


class FinancialVectorStore:
    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "tw_stock_reports",
        embedding_model: str = "gemini-embedding-001",
    ):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("❌ 找不到 GEMINI_API_KEY！請確認 .env 檔案已正確設定並存檔。")

        self.genai_client = genai.Client(api_key=api_key)
        self.embedding_model = embedding_model

        # 初始化本機持久化 ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed_texts(self, texts: list[str], batch_size: int = 15) -> list[list[float]]:
        """將文字清單分小批呼叫 Gemini Embedding API，內建限速與 429 自動重試"""
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for batch_idx, i in enumerate(range(0, len(texts), batch_size), start=1):
            batch = texts[i : i + batch_size]
            if total_batches > 1:
                print(f"   ⏳ 正在轉換向量：第 {batch_idx}/{total_batches} 批（共 {len(batch)} 個片段）...")

            for attempt in range(3):
                try:
                    response = self.genai_client.models.embed_content(
                        model=self.embedding_model,
                        contents=batch,
                    )
                    all_embeddings.extend([item.values for item in response.embeddings])
                    break
                except ClientError as e:
                    if "429" in str(e) and attempt < 2:
                        print("   🚦 觸發免費版每分鐘額度上限，自動休息 60 秒後繼續...")
                        time.sleep(60)
                    else:
                        raise

            # 若還有下一批，稍微暫停以控制每分鐘 token 流量
            if batch_idx < total_batches:
                time.sleep(22)

        return all_embeddings

    def add_chunks(self, chunks: list[dict]) -> int:
        """將切塊後的片段寫入 ChromaDB（若同檔名已存在會先清除舊資料避免重複）"""
        if not chunks:
            return 0

        source_name = chunks[0]["metadata"]["source"]
        self.delete_source(source_name)

        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        embeddings = self._embed_texts(documents)

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    @staticmethod
    def _expand_financial_query(query: str) -> str:
        """將常見季度簡寫擴充為台股季報與法說會報告常見寫法（如 Q2 -> Q2 2Q 第二季）"""
        quarter_map = {
            "1": "Q1 1Q 第一季",
            "2": "Q2 2Q 第二季",
            "3": "Q3 3Q 第三季",
            "4": "Q4 4Q 第四季",
        }

        def repl(match: re.Match) -> str:
            return quarter_map.get(match.group(1), match.group(0))

        return re.sub(r"(?i)q([1-4])(?![0-9])", repl, query)

    def _query_single_where(
        self,
        query_embedding: list[float],
        n_results: int,
        where_clause: dict | None,
    ) -> list[dict]:
        """執行單一條件的 Chroma 向量查詢並整理回傳格式"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                hits.append(
                    {
                        "text": doc,
                        "source": meta.get("source", "未知檔案"),
                        "page": meta.get("page", "?"),
                        "score": round(1 - dist, 4),
                    }
                )
        return hits

    def search(
        self,
        query: str,
        top_k: int = 6,
        source_filter: str | None = None,
    ) -> list[dict]:
        """
        根據問題檢索最相關的片段：
        - 若指定 source_filter：僅從該份季報檢索 Top-k。
        - 若未指定且庫內有多份季報：每份季報各自保底撈取最相關片段後合併，避免新上傳季報被舊檔擠掉。
        """
        if self.collection.count() == 0:
            return []

        expanded_query = self._expand_financial_query(query)
        query_embedding = self._embed_texts([expanded_query])[0]

        if source_filter:
            return self._query_single_where(query_embedding, top_k, {"source": source_filter})

        sources = self.list_sources()
        if len(sources) <= 1:
            return self._query_single_where(query_embedding, top_k, None)

        per_source_k = max(3, (top_k + len(sources) - 1) // len(sources))
        merged_hits = []
        for src in sources:
            merged_hits.extend(
                self._query_single_where(query_embedding, per_source_k, {"source": src})
            )

        merged_hits.sort(key=lambda x: x["score"], reverse=True)
        return merged_hits[: max(top_k, len(sources) * 3)]

    def preview_source(self, source_name: str) -> str:
        """取得某份季報的第 1 筆片段文字，用來確認內容是否正常"""
        data = self.collection.get(where={"source": source_name}, limit=1, include=["documents"])
        if data and data["documents"]:
            return data["documents"][0]
        return "（無內容）"

    def list_sources(self) -> list[str]:
        """列出目前資料庫中已存入的所有季報檔名"""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["metadatas"])
        sources = {m["source"] for m in data["metadatas"] if m and "source" in m}
        return sorted(sources)

    def delete_source(self, source_name: str):
        """刪除特定一份季報的向量資料"""
        existing = self.collection.get(where={"source": source_name})
        if existing and existing["ids"]:
            self.collection.delete(ids=existing["ids"])

    def clear_all(self):
        """清空整個資料庫"""
        all_data = self.collection.get()
        if all_data and all_data["ids"]:
            self.collection.delete(ids=all_data["ids"])


# 👇 本機快速測試用：執行 python core/vector_store.py 即可驗證向量寫入與檢索
if __name__ == "__main__":
    from pathlib import Path
    from pdf_parser import parse_pdf_to_chunks

    pdf_files = list(Path("data").glob("*.pdf"))
    if not pdf_files:
        print("⚠️ data/ 資料夾裡沒有 PDF，請先放入一份季報再測試！")
    else:
        store = FinancialVectorStore()
        for pdf_path in pdf_files:
            print(f"📥 正在解析並轉向量存入資料庫：{pdf_path.name} ...")
            chunks = parse_pdf_to_chunks(pdf_path)
            count = store.add_chunks(chunks)
            print(f"✅ 已存入 {count} 個向量片段！")

        print(f"\n📚 目前資料庫內的季報：{store.list_sources()}")

        test_query = "Q2 和 Q3 的營業收入與毛利率變化"
        print(f"\n🔍 測試檢索問題：「{test_query}」")
        results = store.search(test_query, top_k=4)
        for i, hit in enumerate(results, start=1):
            print(f"\n--- 第 {i} 名（相似度：{hit['score']} | 來源：{hit['source']} 第 {hit['page']} 頁）---")
            print(hit["text"][:180] + "...")
