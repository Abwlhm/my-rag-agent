import logging
from test.loader import load_txt
from test.splitter import split_txt
from test.embed import embedding_model
from test.milvus import upsertToMilvus, retrieve
from test.create_agent import agent

file_path = "assets/demo_txt_1.txt"
query = "当前标准订阅套餐分为哪几档？"


def create_user_prompt() -> str:
    context_blocks = []
    print("================== 检索结果 ==================")
    for i, hit in enumerate(hit_trunks, start=1):
        id = hit["entity"]["id"]
        score = hit["distance"]
        text = hit["entity"]["text"]
        source = hit["entity"].get("source", "unknown")

        print(f"Trunk[{i}] id={id} score={score:.4f} source={source} \n{text}\n")

        context_blocks.append(f"[片段{i} | id={id} | source={source}]\n{text}")
    print("================== 检索结果 ==================")
    context = "\n\n".join(context_blocks)

    return f"""上下文：
    {context}

    问题：
    {query}
    """


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    logger = logging.getLogger(__name__)

    documents = load_txt(file_path)
    chunks = split_txt(documents)
    logger.info(f"文档共切分为{len(chunks)}个chunk")

    texts = [trunk.page_content for trunk in chunks]
    vectors = embedding_model.embed_documents(texts)
    data = [
        {
            "id": i,
            "vector": vectors[i],
            "text": texts[i],
            "source": file_path,
        }
        for i in range(len(texts))
    ]
    upsertToMilvus(data)

    query_vector = embedding_model.embed_query(query)
    hit_trunks = retrieve(query_vector, limit=10)

    user_prompt = create_user_prompt()
    result = agent.invoke(
        {
            "messages": [{"role": "user", "content": user_prompt}],
        }
    )
    final_msg = result["messages"][-1]

    print("====================最终回答====================")
    final_msg.pretty_print()
