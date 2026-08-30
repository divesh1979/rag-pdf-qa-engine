import os
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentProcessor:
    """
    Handles PDF document loading, text extraction, dynamic chunking,
    and metadata normalization for vector indexing.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        """
        Initialize DocumentProcessor with chunking hyperparameters.
        
        Args:
            chunk_size: Maximum character length per text chunk.
            chunk_overlap: Overlapping character count between consecutive chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def load_single_pdf(self, file_path: str) -> List[Document]:
        """
        Load a single PDF document.
        
        Args:
            file_path: Absolute path to the PDF file.
            
        Returns:
            List of raw Document objects per page.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found at path: {file_path}")

        loader = PyPDFLoader(file_path)
        documents = loader.load()
        self._normalize_metadata(documents, os.path.basename(file_path))
        return documents

    def load_directory(self, dir_path: str, glob_pattern: str = "*.pdf") -> List[Document]:
        """
        Load all PDF documents within a directory.
        
        Args:
            dir_path: Absolute path to directory containing PDFs.
            glob_pattern: Glob pattern to filter PDF files.
            
        Returns:
            List of raw Document objects across all PDFs.
        """
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"Directory not found at path: {dir_path}")

        loader = PyPDFDirectoryLoader(dir_path, glob=glob_pattern)
        documents = loader.load()
        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            doc.metadata["source_file"] = os.path.basename(source)
            doc.metadata["page"] = doc.metadata.get("page", 0) + 1  # 1-indexed page display
        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split loaded documents into optimal chunks for embedding generation.
        
        Args:
            documents: List of raw Document objects.
            
        Returns:
            List of chunked Document objects.
        """
        chunks = self.text_splitter.split_documents(documents)
        print(f"Processed {len(documents)} raw pages into {len(chunks)} text chunks.")
        return chunks

    def _normalize_metadata(self, documents: List[Document], default_filename: str) -> None:
        """Sanitize and standardize metadata attributes."""
        for doc in documents:
            doc.metadata["source_file"] = default_filename
            # PyPDF loader uses 0-based indexing for pages, increment for human readability
            raw_page = doc.metadata.get("page", 0)
            doc.metadata["page"] = raw_page + 1 if isinstance(raw_page, int) else raw_page
