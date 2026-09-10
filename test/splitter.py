from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=20,
    chunk_overlap=0,
    separators=[
        "\n\n",
        "\n",
        "。",
        "；",
        ";",
        "！",
        "!",
        "？",
        "?",
        "，",
        ",",
        " ",
        "",
    ],
    add_start_index=True,
)

text = "我们的道路将通往何处\n\n大大大大大大大大大大人人为我\n\n记忆管理功能记忆管理功能记忆管理功能"

paragraphs = text_splitter.split_text(text)

for i, chunk in enumerate(paragraphs):
    print("-" * 50)
    print(f"块{i + 1}：长度: {len(chunk)}")
    print(chunk)
