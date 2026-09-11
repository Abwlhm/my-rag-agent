from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


def load_txt(file_path: str, encoding: str = "utf-8") -> list[Document]:
    loader = TextLoader(file_path=file_path, encoding=encoding)
    return loader.load()

if __name__ == "__main__":
    documents = load_txt("assets/demo_txt_1.txt")
    print("document 数量：", len(documents))
    print(documents)
