from pymilvus import MilvusClient
from rich import print as rprint
from embed import embedding_model

client = MilvusClient("http://localhost:19530")
db_name = "rag_demo"
collection_name = "docs"
Embedding_DIM = 4096


def create_docs():
    existed_databases = client.list_databases()

    print("existed_databases:")
    for db in existed_databases:
        print(db)
    print("-" * 50)

    if db_name not in existed_databases:
        client.create_database(db_name=db_name)

    client.use_database(db_name=db_name)

    existed_collections = client.list_collections()
    print("existed_collections:")
    for collec in existed_collections:
        print(collec)
    print("-" * 50)

    if collection_name not in existed_collections:
        client.create_collection(
            collection_name=collection_name,
            dimension=Embedding_DIM,
            metric_type="COSINE",
            auto_id=False,
        )


def list_collections():
    existed_collections = client.list_collections()
    print("existed_collections:")
    for collec in existed_collections:
        print(collec)
    print("-" * 50)


if __name__ == "__main__":
    client.use_database(db_name=db_name)
    list_collections()
    if client.has_collections(collection_name=collection_name):
        client.drop_collection(collection_name=collection_name)
    client.create_collection(
        collection_name=collection_name,
        dimension=Embedding_DIM,
        metric_type="COSINE",
        auto_id=False,
    )

    list_collections()
    metadata = client.describe_collection(collection_name=collection_name)
    rprint(metadata)

    texts = ["水果", "家具", "宇宙", "漂亮"]
    vectors = embedding_model.embed_documents(texts)

    data = [
        {"id": i, "vector": vectors[i], "text": texts[i]} for i in range(len(texts))
    ]
    insert_res = client.upsert(
        collection_name=collection_name,
        data=data,
    )
    print("insert result : ", insert_res)
    print("-" * 50)
    client.flush(collection_name=collection_name)

    stats = client.get_collection_stats(collection_name=collection_name)
    print("stats : ", stats)
    print("-" * 50)

    results = client.query(
        collection_name=collection_name,
        filter="",
        output_fields=["id", "text"],
        limit=100,
    )

    for res in results:
        print(res)
    print("-" * 50)

    query = "好看"
    query_vector = embedding_model.embed_query(query)
    results = client.search(
        collection_name=collection_name,
        data=[query_vector],
        limit=10,
        output_fields=["id", "text"],
    )

    print("query:", query)
    for res in results[0]:
        print(res)
    print("-" * 50)

    print("\n\nDONE!")
