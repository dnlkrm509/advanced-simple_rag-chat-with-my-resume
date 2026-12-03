from typing import List, Dict, Any
from langchain_core.documents import Document

import ssl
import certifi
import os
import asyncio
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_tavily import TavilyMap, TavilyExtract

from log import (
    Color,
    log_info,
    log_success,
    log_error,
    log_warning,
    log_header
)

ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


PERSIST_DIRECTORY = "./.chroma"
COLLECTION_NAME = "rag-chroma"

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    show_progress_bar=False,
    chunk_size=50,
    retry_min_seconds=10
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIRECTORY,
)

tavily_map = TavilyMap(
    max_depth=5,
    max_breadth=40,
    limit=1000,
)

tavily_extract = TavilyExtract()

GITHUB_URL = "https://github.com/dnlkrm509"
PDF_PATH = "./Daniel Karimi CV.pdf"


def get_document_urls(url: str) -> List[str]:
    """Find every page on my githup."""
    site_map = tavily_map.invoke({"url": url})

    if not isinstance(site_map, dict):
        log_error(f"TavilyMap returned unexpected response: {site_map}")
        return []
    urls = site_map.get("results", [])
    log_success(f"Successfully mapped {len(urls)} URLs on GitHub.")
    return urls


def chunk_urls(urls: List[str], batch_size: int = 30) -> List[Dict[str, Any]]:
    """Split the urls into chunks for TavilyExtract."""
    chunks = []
    for i in range(0, len(urls), batch_size):
        chunks.append(urls[i : i + batch_size])
    return chunks


async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract one batch of URLs with TavilyExtract."""
    try:
        log_info(f"TavilyExtract: Processing {batch_num} batch with {len(urls)} URLs")
        response = await tavily_extract.ainvoke(input={"urls": urls})
        results = response.get("results", [])
        log_success(f"TavilyExtract: Completed batch {batch_num} - Extracted {len(results)} pages.")
        return results
    except Exception as e:
        log_error(f"TavilyExtract: Failed to extract batch {batch_num} - Error {e}")
        return []


async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain Document."""
    log_header("DOCUMENT EXTRACTION PHASE.")
    log_info(
        f"TavilyExtract: Starting concurrent extraction of {len(url_batches)} batches",
        Color.DARKCYAN
    )
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_docs = []
    failed_batches = 0

    for batch_num, batch_results in enumerate(results, start=1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Failed to extract batch {batch_num} - {batch_results}")
            failed_batches += 1
            continue
        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(
                    f"TavilyExtract: Skipping {result.get('url')} - No content"
                )
                continue

            all_docs.append(
                Document(
                    page_content = result.get("raw_content"),
                    metadata = {"source": result.get("url")}
                )
            )
    log_success(f"TavilyExtract: Completed {len(all_docs)} documents")
    if failed_batches > 0:
        log_warning(f"TavilyExtract: Failed to extract {failed_batches} batches")
    return all_docs


async def index_documents(docs: List[Document], batch_size: int = 20) -> None:
    log_header("__________VEVTOSTORE__________")
    batches = [
        docs[i : i + batch_size]
        for i in range(0, len(docs), batch_size)
    ]
    log_info(f"Splitting into {len(batches)} chunks.", Color.DARKCYAN)

    async def add_document_batch(document_batch: List[Document], batch_num: int) -> None:
        try:
            await asyncio.to_thread(vectorstore.add_documents, document_batch)
            log_success(f"Successfully added {len(document_batch)} documents - batch number {batch_num} / {len(batches)}.")
            return True
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False

    tasks = [
        add_document_batch(doc, i + 1)
        for i, doc in enumerate(batches)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    successes = sum(1 for result in results if result is True)
    if successes == len(batches):
        log_success("All documents have been indexed.")
    else:
        log_warning(f"{successes} / {len(batches)} documents have been indexed.")



async def main():
    log_header("__________INGESTION DOCUMENTS INTO VECTORSTORE__________")
    log_info(f"TavilyMap: Map the website structure and return the urls")
    urls = get_document_urls(GITHUB_URL)
    url_batches = chunk_urls(urls, batch_size=25)
    docs = await async_extract(url_batches)

    log_info(f"PyPDFLoader: Extract all pages from PDF file.", Color.DARKCYAN)
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    log_success(f"Successfully loaded {len(documents)} pages from PDF file.")

    all_docs = docs + documents

    log_info(
        f"Text Splitter: Split {len(all_docs)} documents with 4000 chunk_size and 200 chunk_overlap.",
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=200
    )
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(f"Successfully split {len(splitted_docs)} documents.")
    await index_documents(splitted_docs)

    log_success("Documentation ingestion pipeline finished successfully!")
    log_info("Summary:", Color.BOLD)
    log_info(f"    + URLs: {len(urls)}")
    log_info(f"    + Documents extracted: {len(all_docs)}")
    log_info(f"    + Chunks create: {len(splitted_docs)}")




if __name__ == "__main__":
    asyncio.run(main())