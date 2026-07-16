"""Tests for Chinese-aware evidence chunking."""

from __future__ import annotations

from debate_agent.retrieval.chunker import TextChunker


def test_chunker_preserves_overlap_and_heading_page_metadata() -> None:
    """Large Chinese pages split near natural boundaries with traceable provenance."""
    paragraph = "这是一个关于城市交通政策的完整句子，用来验证中文分句和段落边界。"
    text = "# 交通政策\n\n" + paragraph * 42

    chunks = TextChunker(target_chars=600, max_chars=800, overlap_chars=80).chunk_pages(
        [text]
    )

    assert len(chunks) >= 2
    assert all(len(chunk.content) <= 800 for chunk in chunks)
    assert all(chunk.page_number == 1 for chunk in chunks)
    assert all(chunk.metadata["heading"] == "交通政策" for chunk in chunks)
    assert chunks[0].content[-50:] in chunks[1].content


def test_chunker_merges_a_short_tail_when_it_fits() -> None:
    """A tiny trailing fragment does not become an unhelpful standalone result."""
    chunks = TextChunker(target_chars=500, max_chars=800).chunk_pages(
        ["第一段证据。" * 100 + "结尾。"]
    )

    assert len(chunks) == 1
    assert chunks[0].content.endswith("结尾。")


def test_chunker_keeps_page_metadata_for_each_source_page() -> None:
    """Retrieved material retains its original PDF page number."""
    chunks = TextChunker().chunk_pages(["第一页材料。", "第二页材料。"])

    assert [(chunk.page_number, chunk.content) for chunk in chunks] == [
        (1, "第一页材料。"),
        (2, "第二页材料。"),
    ]


def test_chunker_never_exceeds_maximum_when_a_sentence_is_very_long() -> None:
    """Overlap leaves room for a long source sentence instead of exceeding the cap."""
    chunks = TextChunker(
        target_chars=600, max_chars=800, overlap_chars=100
    ).chunk_pages(["甲" * 1_700])

    assert len(chunks) >= 2
    assert all(len(chunk.content) <= 800 for chunk in chunks)
