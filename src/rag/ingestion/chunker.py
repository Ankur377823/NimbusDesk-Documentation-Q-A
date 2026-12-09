# src/rag/ingestion/chunker.py
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)


def chunk_document(doc):
    chunks = []
    for page, text in doc["pages"]:
        # 1) split at markdown headings (lines starting with #)
        for section in re.split(r"\n(?=#{1,6} )", text):
            heading = section.split("\n")[0].strip("# *") if section.startswith("#") else ""
            # 2) recursively split anything longer than 500 characters
            for part in splitter.split_text(section):
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}::{len(chunks)}",
                    "doc_id": doc["doc_id"],
                    "section": heading,
                    "page": page,
                    "version": doc["version"],
                    "last_updated": doc["last_updated"],
                    "text": part,
                })
    return chunks