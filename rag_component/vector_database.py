import asyncio
import logging

from rag_component.loader import load_txt
from rag_component.splitter import split_txt
from rag_component.embed import embedding_model
from rag_component.milvus import upsertToMilvus, retrieve
from rag_component.rerank import aget_rerank_chunks

async def upload_new_file(file_path: str):
    documents = load_txt(file_path)
