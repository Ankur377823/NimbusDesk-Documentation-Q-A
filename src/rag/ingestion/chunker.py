# src/rag/ingestion/chunker.py
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)


# Headings in plain text (TXT / PDF) have no "#". We accept two styles:
#   an ALL-CAPS line        ->  API RATE LIMITS
#   a short numbered line   ->  1. Password reset
PLAIN_HEADING = r"(?m)^([A-Z][A-Z &/-]{3,60}|\d+\. [A-Z][^.\n]{2,60})$"


def chunk_document(doc):
    chunks = []
    for page, text in doc["pages"]:
        # 0) if the page has no markdown headings, mark the plain-text headings with "## "
        if not re.search(r"(?m)^#", text):
            text = re.sub(PLAIN_HEADING, r"## \1", text)
        # 1) split at markdown headings (lines starting with #)
        for section in re.split(r"\n(?=#{1,6} )", text):
            heading = section.split("\n")[0].strip("# *") if section.startswith("#") else ""
            # 2) recursively split anything longer than 500 characters
            for part in splitter.split_text(section):
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}::{len(chunks)}",
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "source": doc["source"],
                    "section": heading,
                    "page": page,
                    "version": doc["version"],
                    "last_updated": doc["last_updated"],
                    "text": part,
                })
    return chunks