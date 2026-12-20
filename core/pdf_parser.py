import re
from pathlib import Path
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_page_text(text: str) -> str:
    """清理每頁抽取出的文字雜訊與多餘空白"""
    if not text:
        return ""
    text = re.sub(r"^\s*[-~—]\s*\d+\s*[-~—]\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*第\s*\d+\s*頁\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def format_tables_from_page(page) -> str:
    """將單頁中的表格整理成易讀的管線符號(|)格式"""
    tables = page.extract_tables()
    if not tables:
        return ""

    formatted_tables = []
    for table in tables:
        rows = []
        for row in table:
            cleaned_cells = [
                (cell.replace("\n", " ").strip() if cell else "") for cell in row
            ]
            if any(cleaned_cells):
                rows.append(" | ".join(cleaned_cells))
        if rows:
            formatted_tables.append("\n".join(rows))

    return "\n\n[表格資料]\n" + "\n\n".join(formatted_tables) if formatted_tables else ""


def parse_pdf_to_chunks(
    pdf_source,
    filename: str | None = None,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[dict]:
    """讀取 PDF，回傳帶有檔名與頁碼 metadata 的切塊清單"""
    if filename is None:
        filename = Path(pdf_source).name if isinstance(pdf_source, (str, Path)) else "uploaded_report.pdf"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )

    all_chunks = []

    with pdfplumber.open(pdf_source) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned_text = clean_page_text(raw_text)
            table_text = format_tables_from_page(page)

            full_page_content = f"{cleaned_text}\n{table_text}".strip()
            if not full_page_content:
                continue

            page_chunks = splitter.split_text(full_page_content)
            for idx, chunk in enumerate(page_chunks):
                # 關鍵升級：將檔名與頁碼一起編進文字內，讓向量檢索認得公司與季度
                tagged_chunk = f"【文件：{filename}｜第 {page_num} 頁】\n{chunk}"
                all_chunks.append(
                    {
                        "id": f"{filename}_p{page_num}_c{idx}",
                        "text": tagged_chunk,
                        "metadata": {
                            "source": filename,
                            "page": page_num,
                        },
                    }
                )

    return all_chunks


def parse_raw_text_to_chunks(
    raw_text: str,
    source_name: str = "手動貼上季報文字",
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[dict]:
    """支援直接貼上季報純文字的切塊函式"""
    cleaned_text = clean_page_text(raw_text)
    if not cleaned_text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    chunks = splitter.split_text(cleaned_text)
    return [
        {
            "id": f"{source_name}_p1_c{idx}",
            "text": f"【文件：{source_name}｜第 1 頁】\n{chunk}",
            "metadata": {"source": source_name, "page": 1},
        }
        for idx, chunk in enumerate(chunks)
    ]
