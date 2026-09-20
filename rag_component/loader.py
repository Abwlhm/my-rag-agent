"""
文档加载模块：按扩展名分发到 MinerU 在线解析或本地 loader。

分工：
    1. 文档类（pdf / office / 图片 / html）→ MinerU 在线解析（langchain-mineru）
       精度高、表格/公式识别好，但要走「上传 → 轮询 → 下载」的在线流程，单文件几秒到几十秒
    2. 纯文本类（txt / csv / json / md）→ 本地 loader
       同步、毫秒级、不消耗 MinerU 额度（服务端也不支持这些类型，传上去会报 -60002）
"""

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_community.document_loaders import JSONLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_mineru import MinerULoader

# 与项目其它模块保持一致：加载 .env，且后加载的覆盖进程里已有的同名变量
load_dotenv(override=True)


def load_txt(file_path: str, encoding: str = "utf-8") -> list[Document]:
    loader = TextLoader(file_path=file_path, encoding=encoding)
    return loader.load()


def load_csv(file_path: str) -> list[Document]:
    loader = CSVLoader(file_path=file_path)
    return loader.load()


def load_json(
    file_path: str, jq_schema: str = ".", text_content: bool = True
) -> list[Document]:
    loader = JSONLoader(
        file_path=file_path, jq_schema=jq_schema, text_content=text_content
    )
    return loader.load()


def load_markdown(file_path: str) -> list[Document]:
    loader = UnstructuredMarkdownLoader(file_path=file_path)
    return loader.load()


# 纯文本类扩展名 → 本地 loader（MinerU 不支持这些类型，继续本地读）
LOCAL_LOADERS: dict[str, Callable[..., list[Document]]] = {
    ".txt": load_txt,
    ".csv": load_csv,
    ".json": load_json,
    ".md": load_markdown,
    ".markdown": load_markdown,
}

MINERU_EXTENSIONS: frozenset[str] = frozenset(
    {
        # 文档
        ".pdf",
        ".doc",
        ".docx",
        ".ppt",
        ".pptx",
        ".xls",
        ".xlsx",
        # 图片
        ".png",
        ".jpg",
        ".jpeg",
        ".jp2",
        ".webp",
        ".gif",
        ".bmp",
        # 网页（langchain-mineru 会自动切到 MinerU-HTML 模型）
        ".html",
        ".htm",
    }
)

token = os.getenv("MinerU_API_KEY", "")


async def aload_document(
    file_path: str | Path,
    *,
    mode: Literal["precision", "flash"] = "precision",
    ocr: bool = False,
    formula: bool = True,
    table: bool = True,
    language: str = "ch",
    pages: str | None = None,
    timeout: int = 1200,
    **local_kwargs: Any,
) -> list[Document]:
    """
    统一加载入口：按扩展名分发到 MinerU 在线解析或本地 loader。

    参数命名约定（重要）：
        **显式列出的参数都属于 MinerU**，**其余具名参数一律透传给本地 loader**。
        因此显式参数名刻意与 MinerULoader 保持同名（ocr / formula / table …），
        避免同一个概念出现两个名字、被误判进 local_kwargs。

    参数：
        file_path  本地文件路径，或 http(s):// 远程 URL
                   （URL 只走 MinerU，由服务端自己去下载，省掉本地上传那一步）
        mode      "precision"（默认）用你自己的 token，上限 200MB / 200 页；
                  "flash" 免 token，但限制 10MB / 20 页
        ocr       扫描件才需要开启，默认关闭（对应官方 API 的 is_ocr 字段）
        formula   公式识别，默认开启
        table     表格识别，默认开启
        language  文档语言，默认 "ch"（中英）
        pages     页码范围，如 "1-5" 或 "3"（仅 PDF 有效）
        timeout   单个文件的最长等待秒数
        local_kwargs
                  其余具名参数，**只透传给本地 loader**，例如：
                    aload_document("a.json", jq_schema=".items[*]")
                    aload_document("a.txt", encoding="gbk")

    返回：
        list[Document]，其中 page_content 是 MinerU 输出的 Markdown。
        注意：langchain-mineru 只取 Markdown，**不保留页码 / 内容块类型等结构化元数据**；
        确实需要这些时，可以绕开本函数，直接用已被它依赖安装的 mineru-open-sdk。

    抛出：
        ValueError       类型不支持 / precision 模式缺 token / 给 URL 传了纯文本类型 /
                         给 MinerU 类型的文件传了本地 loader 的参数
        FileNotFoundError 本地文件不存在

    说明：
        - MinerU 那段（langchain-mineru 内部走同步 SDK 并轮询）会阻塞几秒到几十秒，
          因此整体放进线程池，避免卡住事件循环
        - 本地 loader 反而**不做**此处理：txt 这类小文件实测 0.16ms，
          线程池调度开销（约 +0.18ms）比读取本身还大
    """
    source = str(file_path)
    is_remote = source.startswith(("http://", "https://"))

    # 取扩展名：URL 要先剥掉查询串 / 锚点（MinerU SDK 内部的 _get_extension 也是这么做的）。
    # 这里用 os.path.splitext 而不是 Path().suffix，是为了同时兼容 Windows 的反斜杠路径
    clean_source = source.split("?")[0].split("#")[0] if is_remote else source
    suffix = os.path.splitext(clean_source)[1].lower()

    # ------------------------------------------------------------------
    # 前置校验：统一放在分发之前，而不是散落到各分支里
    #   ① 类型判断最便宜（纯字符串操作），而且"类型不支持"时文件在不在都解决不了
    #   ② 文件存在性提前判断的两个好处：
    #      - 报错口径统一（原来只有 txt 那条路才有友好提示）
    #      - MinerU 那条路会「先 POST /file-urls/batch 申请上传链接、再读文件」，
    #        文件不存在的话等于白跑一次网络请求，且抛出的是没有上下文的原始异常
    # ------------------------------------------------------------------
    if suffix not in MINERU_EXTENSIONS and suffix not in LOCAL_LOADERS:
        raise ValueError(f"不支持的文件类型：{suffix or '无扩展名'}（{source}）")
    if is_remote and suffix in LOCAL_LOADERS:
        # txt / csv / json / md 这几个本地 loader 只认文件路径，没法处理 URL
        raise ValueError(f"远程 URL 只能交给 MinerU 解析，但 MinerU 不支持 {suffix} 类型（{source}）")
    if not is_remote and not Path(source).is_file():
        raise FileNotFoundError(f"文件不存在或不是常规文件：{source}")

    # ---- 文档类：MinerU 在线解析
    if suffix in MINERU_EXTENSIONS:
        if local_kwargs:
            # 到这里说明调用方传的是本地 loader 的参数，却给了一个 MinerU 类型的文件。
            # 把"我认识哪些参数"直接列出来，比笼统报一句"参数错误"更好定位
            raise ValueError(
                f"未知参数 {list(local_kwargs)}：MinerU 一侧只接受 "
                f"mode / ocr / formula / table / language / pages / timeout（{source}）"
            )

        # token 来自文件顶部读到的 .env。langchain-mineru 自己只认 MINERU_TOKEN 环境变量，
        # 所以必须显式传给 MinerULoader，否则 mode="precision" 会直接抛错
        if mode == "precision" and not token:
            raise ValueError("mode='precision' 需要 token，请在项目根目录的 .env 中配置 MinerU_API_KEY")

        def _load_with_mineru() -> list[Document]:
            """在线解析是同步阻塞的（SDK 内部轮询），放在线程里跑。"""
            loader = MinerULoader(
                source=source,
                mode=mode,
                token=token,
                language=language,
                pages=pages,
                timeout=timeout,
                ocr=ocr,
                formula=formula,
                table=table,
                # split_pages 保持默认 False：置 True 会把 PDF 拆成单页文件后**逐页调用 API**，
                # 一个 20 页文档就是 20 个解析任务，非常浪费额度
            )
            return loader.load()

        return await asyncio.to_thread(_load_with_mineru)

    # ---- 纯文本类：本地 loader（同步、毫秒级，无需 offload）
    # 走到这里 suffix 必然在 LOCAL_LOADERS 中（前置校验已保证），且必为本地文件
    return LOCAL_LOADERS[suffix](file_path, **local_kwargs)


if __name__ == "__main__":
    documents = load_txt("assets/demo_txt_1.txt")
    print("document 数量：", len(documents))
    print(documents)
