import re
from typing import Optional

from .base import Chunk, ChunkResult


class StructuralChunker:
    def __init__(
        self,
        max_chunk_size: int = 512,
        respect_structure: bool = True,
    ):
        self.max_chunk_size = max_chunk_size
        self.respect_structure = respect_structure

    def _detect_format(self, text: str) -> str:
        if text.strip().startswith("<!DOCTYPE html") or text.strip().startswith("<html"):
            return "html"
        lines = text.split("\n")
        md_heading_count = sum(
            1 for line in lines if re.match(r"^#{1,6}\s", line)
        )
        if md_heading_count > 2:
            return "markdown"
        return "plain"

    def _chunk_markdown(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        from langchain_text_splitters import MarkdownHeaderTextSplitter

        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
        ]

        splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
        splits = splitter.split_text(text)

        reusable_splits = []
        for split in splits:
            chunk_meta = dict(metadata or {})
            chunk_meta.update({
                "strategy": "structural_markdown",
                "headers": split.metadata,
            })
            reusable_splits.append(Chunk(
                content=split.page_content,
                metadata=chunk_meta,
                chunk_id=f"struct-md-{len(reusable_splits)}",
            ))
        return reusable_splits

    def _chunk_html(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        try:
            from langchain_text_splitters import HTMLSemanticPreservingSplitter
            from bs4 import Tag

            headers_to_split_on = [
                ("h1", "Header 1"),
                ("h2", "Header 2"),
                ("h3", "Header 3"),
            ]

            def code_handler(element: Tag) -> str:
                data_lang = element.get("data-lang", "")
                if data_lang:
                    return f"<code:{data_lang}>{element.get_text()}</code:"
                return f"<code>{element.get_text()}</code>"

            splitter = HTMLSemanticPreservingSplitter(
                headers_to_split_on=headers_to_split_on,
                separators=["\n\n", "\n", ". ", "! ", "? "],
                max_chunk_size=self.max_chunk_size,
                preserve_images=True,
                preserve_videos=True,
                elements_to_preserve=["table", "ul", "ol", "code"],
                denylist_tags=["script", "style", "head"],
                custom_handlers={"code": code_handler},
            )
            splits = splitter.split_text(text)
        except ImportError:
            splits = self._chunk_plain(text, metadata)

        chunks = []
        for split in splits:
            chunk_meta = dict(metadata or {})
            chunk_meta["strategy"] = "structural_html"
            content = split.page_content if hasattr(split, "page_content") else str(split)
            chunks.append(Chunk(
                content=content,
                metadata=chunk_meta,
                chunk_id=f"struct-html-{len(chunks)}",
            ))
        return chunks

    def _chunk_plain(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        paragraphs = re.split(r"\n\s*\n", text)
        chunks = []
        buffer = []
        buffer_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            para_len = len(para.split())
            if buffer_len + para_len > self.max_chunk_size and buffer:
                chunk_text = "\n\n".join(buffer)
                chunk_meta = dict(metadata or {})
                chunk_meta.update({
                    "strategy": "structural_paragraph",
                    "chunk_size": buffer_len,
                })
                chunks.append(Chunk(
                    content=chunk_text,
                    metadata=chunk_meta,
                    chunk_id=f"struct-plain-{len(chunks)}",
                ))
                buffer = [para]
                buffer_len = para_len
            else:
                buffer.append(para)
                buffer_len += para_len

        if buffer:
            chunk_text = "\n\n".join(buffer)
            chunk_meta = dict(metadata or {})
            chunk_meta.update({
                "strategy": "structural_paragraph",
                "chunk_size": buffer_len,
            })
            chunks.append(Chunk(
                content=chunk_text,
                metadata=chunk_meta,
                chunk_id=f"struct-plain-{len(chunks)}",
            ))
        return chunks

    def chunk(self, text: str, metadata: Optional[dict] = None) -> ChunkResult:
        fmt = self._detect_format(text)

        if fmt == "markdown":
            chunks = self._chunk_markdown(text, metadata)
        elif fmt == "html":
            chunks = self._chunk_html(text, metadata)
        else:
            chunks = self._chunk_plain(text, metadata)

        for c in chunks:
            if "source" not in c.metadata:
                c.metadata["source"] = metadata.get("source", "unknown") if metadata else "unknown"

        stats = {
            "num_chunks": len(chunks),
            "format": fmt,
            "method": "structural",
        }
        return ChunkResult(chunks=chunks, strategy=f"structural_{fmt}", stats=stats)
