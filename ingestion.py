from typing import List, Dict, Any
from github import Github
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

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

github = Github(GITHUB_TOKEN)

MAX_DEPTH = 5

ALLOWED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".cpp", ".c", ".cs",
    ".html", ".css", ".scss",
    ".json", ".yaml", ".yml",
    ".md", ".txt", ".sql",
    ".sh", ".bash", ".ipynb",
    ".xml", ".env.example"
}

IGNORED_DIRECTORIES = {
    "node_modules", "venv", ".venv",
    "__pycache__", ".git", "dist",
    "build", ".next", "coverage",
    "target", "vendor"
}

MAX_FILE_SIZE = 500_000

GITHUB_URLs = [
    "https://github.com/dnlkrm509/advanced-simple_rag-chat-with-my-resume",
    "https://github.com/dnlkrm509/nodejs-advanced-rag-chat-with-my-resume",
    "https://github.com/dnlkrm509/langgraph-course",
    "https://github.com/dnlkrm509/langchain-agent-documentation-helper",
    "https://github.com/dnlkrm509/langchain-course2",
    "https://github.com/dnlkrm509/train_NLP_model_NodeJs",
    "https://github.com/dnlkrm509/Local_Python_RAG_Semantic_Search_PDF_CSV_URL_Excel_AND_Node_Sentiment_Analysis",
    "https://github.com/dnlkrm509/Advanced_Topics_in_Data_Science_and_AI",
    "https://github.com/dnlkrm509/Client_Python_RAG_Semantic_Search_PDF_AND_Node_Sentiment_Analysis",
    "https://github.com/dnlkrm509/Python_RAG_Semantic_Search_PDF",
    "https://github.com/dnlkrm509/Testing_and_Verification",
    "https://github.com/dnlkrm509/Node_does_Sentiment_Analysis",
    "https://github.com/dnlkrm509/individual-project-library-management-system-server",
    "https://github.com/dnlkrm509/individual-project-library-management-system-client",
    "https://github.com/dnlkrm509/full-stack-after-school-classes-server",
    "https://github.com/dnlkrm509/full-stack-after-school-classes-client",
    "https://github.com/dnlkrm509/shop",
    "https://github.com/dnlkrm509/serverless-websocket-dosplay-currency-real-time",
    "https://github.com/dnlkrm509/Library-Management-System",
    "https://github.com/dnlkrm509/Software-Engineering-Systems-Ltd",
    "https://github.com/dnlkrm509/Operating-Systems-bank-algorithm-bash",
    "https://github.com/dnlkrm509/Login",
    "https://github.com/dnlkrm509/java-task2-ship-system",
    "https://github.com/dnlkrm509/web-application-and-databases-part2",
    "https://github.com/dnlkrm509/task1-NFL-superbowls",
    "https://github.com/dnlkrm509/java-dice-game",
    "https://github.com/dnlkrm509/game-website",
    "https://github.com/dnlkrm509/caspian-treasure",
    "https://github.com/dnlkrm509/caspian-treasure-server",
    "https://github.com/dnlkrm509/task-manager",
    "https://github.com/dnlkrm509/e-commerce",
    "https://github.com/dnlkrm509/E-Commerce-sample"
]


def collect_github_repository(
    repo_url: str,
    max_depth: int = MAX_DEPTH
) -> List[Document]:

    repo_name = repo_url.rstrip("/").split("/")[-1]
    owner_name = repo_url.rstrip("/").split("/")[-2]

    repo = github.get_repo(f"{owner_name}/{repo_name}")

    documents = []

    def traverse(path="", depth=0):
        if depth > max_depth:
            return

        try:
            contents = repo.get_contents(path)
        except Exception as e:
            print(f"Error reading {path}: {e}")
            return

        for item in contents:
            if item.type == "dir":
                if item.name in IGNORED_DIRECTORIES:
                    continue

                if depth < max_depth:
                    traverse(item.path, depth + 1)

            elif item.type == "file":
                extension = os.path.splitext(item.name)[1].lower()

                if extension not in ALLOWED_EXTENSIONS:
                    continue

                if item.size > MAX_FILE_SIZE:
                    continue

                try:
                    content = item.decoded_content.decode(
                        "utf-8",
                        errors="replace"
                    )

                    if not content.strip():
                        continue

                    documents.append(
                        Document(
                            page_content=content,
                            metadata={
                                "repository": repo.full_name,
                                "repository_url": repo.html_url,
                                "source": item.html_url,
                                "file_path": item.path,
                                "file_name": item.name,
                                "extension": extension,
                                "depth": depth,
                                "branch": repo.default_branch
                            }
                        )
                    )

                except Exception as e:
                    print(f"Error processing {item.path}: {e}")

    traverse()

    print(
        f"{repo.full_name}: "
        f"Collected {len(documents)} source files."
    )

    return documents


def collect_all_repositories(
    repository_urls: List[str]
) -> List[Document]:

    all_documents = []

    for repo_url in repository_urls:

        try:
            documents = collect_github_repository(repo_url)
            all_documents.extend(documents)

        except Exception as e:
            print(f"Repository failed: {repo_url}: {e}")

    return all_documents


PDF_PATH = "./Daniel Karimi CV.pdf"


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

    log_header("__________REPOSITORY INGESTION__________")

    # 1. Collect source code from GitHub
    log_info("Collecting GitHub source code...")

    code_documents = await asyncio.to_thread(
        collect_all_repositories,
        GITHUB_URLs
    )

    # 2. Collect PDF
    log_info("Loading CV PDF...")

    loader = PyPDFLoader(PDF_PATH)
    pdf_documents = loader.load()

    # 3. Combine documents
    all_docs = code_documents + pdf_documents

    # 4. Split documents
    code_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=300,
        separators=[
            "\nclass ",
            "\ndef ",
            "\nasync def ",
            "\nfunction ",
            "\nexport ",
            "\n\n",
            "\n",
            " ",
            ""
        ],
        keep_separator=True
    )

    splitted_docs = code_splitter.split_documents(all_docs)

    log_success(
        f"Created {len(splitted_docs)} chunks."
    )

    # 5. Index into Chroma
    await index_documents(splitted_docs)

    log_success("Repository ingestion completed!")
    log_info("Summary:", Color.BOLD)
    log_info(f"    + URLs: {len(GITHUB_URLs)}")
    log_info(f"    + Documents extracted: {len(all_docs)}")
    log_info(f"    + Chunks create: {len(splitted_docs)}")




if __name__ == "__main__":
    asyncio.run(main())