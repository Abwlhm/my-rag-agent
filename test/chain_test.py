import logging
from test.loader import load_txt
from test.splitter import split_txt
from test.embed import embedding_model
from test.milvus import upsertToMilvus, retrieve
from test.create_agent import agent
from test.rerank import get_rerank_chunks

file_path = "assets/demo_txt_1.txt"
query = "当前标准订阅套餐分为哪几档？"


def print_retrieve_chunks():
    print("================== 检索结果 ==================")
    for i, chunk in enumerate(retrieve_chunks, start=1):
        id = chunk["entity"]["id"]
        score = chunk["distance"]
        text = chunk["entity"]["text"]
        source = chunk["entity"].get("source", "unknown")

        print(f"Trunk[{i}] | id={id} | score={score:.5f} | source={source} \n{text}\n")

    print("================== 检索结果 ==================")


def print_rerank_chunks():
    print("================== Rerank结果 ==================")
    for i, chunk in enumerate(rerank_chunks, start=1):
        relevance_score = chunk.metadata["relevance_score"]
        text = chunk.page_content

        print(f"Trunk[{i}] | metadata={chunk.metadata} \n{text}\n")

    print("================== Rerank结果 ==================")


def assemble_user_prompt() -> str:
    context_blocks = []
    for i, chunk in enumerate(rerank_chunks, start=1):
        metadata = chunk.metadata
        text = chunk.page_content

        context_blocks.append(f"[片段{i} | metadata={metadata}]\n{text}")

    context = "\n\n".join(context_blocks)
    return f"""上下文：
    {context}

    问题：
    {query}
    """


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s"
    )
    logger = logging.getLogger(__name__)

    documents = load_txt(file_path)
    chunks = split_txt(documents)
    logger.info(f"文档共切分为{len(chunks)}个chunk")

    texts = [chunk.page_content for chunk in chunks]
    vectors = embedding_model.embed_documents(texts)
    data = [
        {
            "id": i,
            "vector": vectors[i],
            "text": texts[i],
            "source": file_path,
            "metadata": chunks[i].metadata,
        }
        for i in range(len(texts))
    ]
    upsertToMilvus(data)

    query_vector = embedding_model.embed_query(query)
    retrieve_chunks = retrieve(query_vector, limit=10)
    print_retrieve_chunks()

    rerank_chunks = get_rerank_chunks(retrieve_chunks, query)
    print_rerank_chunks()

    user_prompt = assemble_user_prompt()
    result = agent.invoke(
        {
            "messages": [{"role": "user", "content": user_prompt}],
        }
    )
    final_msg = result["messages"][-1]

    print("====================最终回答====================")
    final_msg.pretty_print()
