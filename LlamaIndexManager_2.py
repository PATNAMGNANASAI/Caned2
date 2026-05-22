# LlamaIndexManager1.py
# Use stdlib sqlite3 if pysqlite3 isn't available, and register the module name
try:
    import pysqlite3 as _db
except ImportError:
    import sqlite3 as _db

import sys
# ensure both names point to the same module for libraries expecting either
sys.modules.setdefault('pysqlite3', _db)
sys.modules.setdefault('sqlite3', _db)

import os
import re
from pathlib import Path
from dotenv import load_dotenv

import chromadb
import torch

from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import VectorStoreIndex, Settings, Document, PromptTemplate
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import ImageNode

import llama_index.core.schema  # noqa: F401

from docling.document_converter import DocumentConverter, PdfFormatOption, WordFormatOption, ImageFormatOption, ExcelFormatOption, CsvFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, PaginatedPipelineOptions, smolvlm_picture_description
from docling.datamodel.base_models import InputFormat
from docling_core.types.doc.document import ImageRefMode

from prompts import RAG_QA_TEMPLATE

load_dotenv()

class clsLlamaIndexManager:
    _instance = None
    COLLECTION_NAME = "global_knowledge_base"

    @staticmethod
    def get_instance():
        if clsLlamaIndexManager._instance is None:
            clsLlamaIndexManager._instance = clsLlamaIndexManager()
        return clsLlamaIndexManager._instance

    def __init__(self):
        Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

        self.base_vectorstore_dir = os.getenv("VECTOR_STORE_PATH", "./chroma_db")
        self.data_dir = os.getenv("DATA_PATH", "./data")
        self.db_client = chromadb.PersistentClient(path=self.base_vectorstore_dir)
        
        pdf_options = PdfPipelineOptions()
        pdf_options.do_picture_description = True
        pdf_options.picture_description_options = smolvlm_picture_description
        pdf_options.generate_picture_images = True

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pdf_options),
                InputFormat.DOCX: WordFormatOption(pipeline_options=PaginatedPipelineOptions()),
                InputFormat.XLSX: ExcelFormatOption(pipeline_options=PaginatedPipelineOptions()),
                InputFormat.CSV: CsvFormatOption(pipeline_options=PaginatedPipelineOptions()),
            }
        )

        os.makedirs(self.data_dir, exist_ok=True)
        self.index = self._load_or_create_index()

    def _load_or_create_index(self):
        chroma_collection = self.db_client.get_or_create_collection(self.COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        return VectorStoreIndex.from_vector_store(vector_store)

    def simple_document_search(self, query_str: str) -> list:
        """Just returns a list of matching filenames based on the query."""
        try:
            retriever = self.index.as_retriever(similarity_top_k=5)
            nodes = retriever.retrieve(query_str)
            document_list = list(set([node.metadata.get("filename") for node in nodes if node.metadata.get("filename")]))
            return document_list
        except Exception as e:
            print(f"Error in simple search: {e}")
            return []

    def get_ai_query_engine(self):
        """Returns the engine equipped with our strict extraction prompt."""
        qa_template = PromptTemplate(RAG_QA_TEMPLATE)
        return self.index.as_query_engine(similarity_top_k=7, text_qa_template=qa_template)

    def run_ingest(self, filename):
        """Ingests a file straight from the data folder."""
        file_path = os.path.join(self.data_dir, filename)
        if not os.path.isfile(file_path):
            print(f"File {filename} not found in {self.data_dir}")
            return False

        print(f"Starting ingestion for: {filename}")
        docling_result = self.converter.convert(file_path)

        output_dir = Path("./doclingstore")
        os.makedirs(output_dir, exist_ok=True)
        md_filepath = (output_dir / f"{Path(file_path).stem}-with-images.md").resolve()

        docling_result.document.save_as_markdown(md_filepath, image_mode=ImageRefMode.REFERENCED, include_annotations=True)

        with open(md_filepath, "r", encoding="utf-8") as f:
            markdown_content = f.read()

        all_nodes = []
        image_pattern = re.compile(r"!\[.*?\]\((/.*?)\)")
        for match in image_pattern.finditer(markdown_content):
            image_path = match.group(1).strip()
            if os.path.exists(image_path):
                img_node = ImageNode(image=image_path)
                img_node.metadata = {"filename": filename, "filepath": file_path}
                all_nodes.append(img_node)

        text_nodes = SentenceSplitter().get_nodes_from_documents([Document(text=markdown_content)])
        for node in text_nodes:
            if getattr(node, 'metadata', None) is None: node.metadata = {}
            node.metadata["filename"] = filename
            node.metadata["filepath"] = file_path

        all_nodes.extend(text_nodes)
        self.index.insert_nodes(all_nodes)
        print(f"Successfully ingested {filename} ({len(all_nodes)} nodes).")
        return True