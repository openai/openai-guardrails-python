"""Tests for create_vector_store helper."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import BinaryIO

    from openai import AsyncOpenAI

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from guardrails.utils.create_vector_store import SUPPORTED_FILE_TYPES, _entry_info, _handle_matches, create_vector_store_from_path


class _FakeAsyncOpenAI:
    def __init__(self) -> None:
        self._vector_store_id = "vs_123"
        self._file_counter = 0
        self._file_status: list[str] = []
        self.stores: list[str] = []
        self.uploads: list[tuple[str, bytes]] = []

        async def create_vector_store(name: str) -> SimpleNamespace:
            self.stores.append(name)
            return SimpleNamespace(id=self._vector_store_id)

        async def add_file(vector_store_id: str, file_id: str) -> None:
            self._file_status.append("processing")

        async def list_files(vector_store_id: str) -> SimpleNamespace:
            if self._file_status:
                self._file_status = ["completed" for _ in self._file_status]
            return SimpleNamespace(data=[SimpleNamespace(status=s) for s in self._file_status])

        async def create_file(file: BinaryIO, purpose: str) -> SimpleNamespace:
            assert purpose == "assistants"
            self.uploads.append((Path(file.name).name, file.read()))
            self._file_counter += 1
            return SimpleNamespace(id=f"file_{self._file_counter}")

        self.vector_stores = SimpleNamespace(
            create=create_vector_store,
            files=SimpleNamespace(create=add_file, list=list_files),
        )
        self.files = SimpleNamespace(create=create_file)


@pytest.mark.asyncio
async def test_create_vector_store_from_directory(tmp_path: Path) -> None:
    """Supported files inside directory should be uploaded and vector store id returned."""
    sample_file = tmp_path / "doc.txt"
    sample_file.write_text("data")

    client = _FakeAsyncOpenAI()

    vector_store_id = await asyncio.wait_for(create_vector_store_from_path(tmp_path, cast("AsyncOpenAI", client)), timeout=1)

    assert vector_store_id == "vs_123"  # noqa: S101
    assert client.uploads == [("doc.txt", b"data")]


@pytest.mark.asyncio
async def test_create_vector_store_no_supported_files(tmp_path: Path) -> None:
    """Directory without supported files should raise ValueError."""
    (tmp_path / "ignored.bin").write_text("data")
    client = _FakeAsyncOpenAI()

    with pytest.raises(ValueError):
        await create_vector_store_from_path(tmp_path, cast("AsyncOpenAI", client))
    assert client.stores == []


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Cannot create test symlinks: {exc}")


@pytest.mark.asyncio
async def test_mixed_tree_uploads_only_regular_documents(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    nested = root / "nested"
    nested.mkdir(parents=True)
    document = nested / "report.PDF"
    document.write_bytes(b"approved")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "other.txt").write_bytes(b"outside")
    (outside / "private.bin").write_bytes(b"private")
    _link(root / "alias.txt", outside / "private.bin")
    _link(root / "linked", outside)
    _link(nested / "copy.pdf", document)
    _link(nested / "broken.md", outside / "missing")
    (nested / "skip.bin").write_bytes(b"unsupported")
    if hasattr(os, "mkfifo"):
        os.mkfifo(root / "pipe.txt")

    client = _FakeAsyncOpenAI()
    await create_vector_store_from_path(root, cast("AsyncOpenAI", client))
    assert client.stores == ["anti_hallucination_docs"]
    assert client.uploads == [("report.PDF", b"approved")]


@pytest.mark.asyncio
async def test_linked_inputs_never_create_remote_resources(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    real = outside / "real.txt"
    real.write_bytes(b"outside")
    _link(docs / "file.txt", real)
    _link(tmp_path / "linked", outside)

    client = _FakeAsyncOpenAI()
    for path in (docs / "file.txt", tmp_path / "linked", docs):
        with pytest.raises(ValueError):
            await create_vector_store_from_path(path, cast("AsyncOpenAI", client))
    assert client.stores == []
    assert client.uploads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["file-link", "parent-link", "different-file", "recreated"])
async def test_replaced_document_is_skipped_after_store_creation(tmp_path: Path, replacement: str) -> None:
    root = tmp_path / "docs"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (root / "keep.txt").write_bytes(b"safe")
    doc = nested / "target.txt"
    doc.write_bytes(b"original")
    outside = tmp_path / "outside" / "target.txt"
    outside.parent.mkdir()
    outside.write_bytes(b"replacement")
    client = _FakeAsyncOpenAI()
    create = client.vector_stores.create

    async def swap(name: str) -> SimpleNamespace:
        store: SimpleNamespace = await create(name=name)
        if replacement == "parent-link":
            # The file identity still matches, but its parent is now a link.
            moved = nested.rename(tmp_path / "moved")
            _link(nested, moved)
        elif replacement == "file-link":
            doc.unlink()
            _link(doc, outside)
        elif replacement == "recreated":
            # Unlink first so a filesystem may recycle the inode.
            doc.unlink()
            doc.write_bytes(b"new content")
        else:
            outside.replace(doc)
        return store

    client.vector_stores.create = swap
    await create_vector_store_from_path(root, cast("AsyncOpenAI", client))
    assert client.uploads == [("keep.txt", b"safe")]


@pytest.mark.asyncio
async def test_disappearing_descendants_do_not_drop_valid_siblings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "keep.md").write_bytes(b"safe")
    transient = tmp_path / "transient.txt"
    transient.write_bytes(b"temporary")
    folder = tmp_path / "transient"
    folder.mkdir()
    walk = os.walk

    def remove_entries(root: Path) -> Iterator[tuple[str, list[str], list[str]]]:
        for entry in walk(root):
            transient.unlink()
            folder.rmdir()
            yield entry

    client = _FakeAsyncOpenAI()
    monkeypatch.setattr(os, "walk", remove_entries)
    await create_vector_store_from_path(tmp_path, cast("AsyncOpenAI", client))
    assert client.uploads == [("keep.md", b"safe")]
    with pytest.raises(FileNotFoundError):
        await create_vector_store_from_path(transient, cast("AsyncOpenAI", client))
    assert len(client.stores) == 1


@pytest.mark.asyncio
async def test_portable_open_rechecks_linked_parent_before_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    doc = root / "doc.txt"
    doc.write_bytes(b"original")
    original_open = os.open

    def redirect_parent(path: Path, flags: int) -> int:
        moved = root.rename(tmp_path / "moved")
        _link(root, moved)
        return original_open(path, flags)

    client = _FakeAsyncOpenAI()
    monkeypatch.setattr(os, "supports_dir_fd", set())
    monkeypatch.setattr(os, "open", redirect_parent)
    with pytest.raises(ValueError, match="No supported files"):
        await create_vector_store_from_path(doc, cast("AsyncOpenAI", client))
    assert root.is_symlink()
    assert client.stores == []
    assert client.uploads == []


@pytest.mark.skipif(sys.platform != "win32", reason="Compare canonical Windows names with the native file handle")
def test_windows_verification_preserves_case(tmp_path: Path) -> None:
    doc = tmp_path.resolve(strict=True) / "report.txt"
    doc.write_bytes(b"safe")
    other = doc.with_name("Report.txt")
    assert _entry_info(doc) is not None
    assert _entry_info(other) is None
    with doc.open("rb") as stream:
        assert _handle_matches(stream.fileno(), doc)
        assert not _handle_matches(stream.fileno(), other)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Exercise descriptor path validation with procfs")
async def test_portable_open_rejects_a_redirect_even_if_path_checks_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    doc = root / "doc.txt"
    doc.write_bytes(b"safe")
    outside = tmp_path / "doc.txt"
    outside.write_bytes(b"outside")
    original_open = os.open
    lstat = Path.lstat

    # Model a parent redirected during each lstat and open, but restored at resolve.
    def redirected_stat(path: Path) -> os.stat_result:
        return lstat(outside if path == doc else path)

    def redirected_open(path: Path, flags: int) -> int:
        return original_open(outside if path == doc else path, flags)

    client = _FakeAsyncOpenAI()
    monkeypatch.setattr(os, "supports_dir_fd", set())
    monkeypatch.setattr(Path, "lstat", redirected_stat)
    monkeypatch.setattr(os, "open", redirected_open)
    with pytest.raises(ValueError, match="No supported files"):
        await create_vector_store_from_path(root, cast("AsyncOpenAI", client))
    assert client.stores == []
    assert client.uploads == []


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires a FIFO")
async def test_transient_regular_file_metadata_cannot_authorize_store_creation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    pipe = root / "pipe.txt"
    os.mkfifo(pipe)
    outside = tmp_path / "pipe.txt"
    outside.write_bytes(b"outside")
    lstat = Path.lstat

    def redirected_stat(path: Path) -> os.stat_result:
        return lstat(outside if path == pipe else path)

    client = _FakeAsyncOpenAI()
    monkeypatch.setattr(Path, "lstat", redirected_stat)
    with pytest.raises(ValueError, match="No supported files"):
        await create_vector_store_from_path(root, cast("AsyncOpenAI", client))
    assert client.stores == []
    assert client.uploads == []


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="Simulate a searchable ancestor on a system without O_PATH")
async def test_search_only_ancestor_permits_readable_documents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_bytes(b"safe")
    original_open = os.open

    def search_only(path: str | Path, flags: int, *, dir_fd: int | None = None) -> int:
        if path == tmp_path.name and flags & os.O_DIRECTORY:
            raise PermissionError
        return original_open(path, flags, dir_fd=dir_fd)

    client = _FakeAsyncOpenAI()
    monkeypatch.delattr(os, "O_PATH", raising=False)
    monkeypatch.setattr(os, "supports_dir_fd", {search_only})
    monkeypatch.setattr(os, "open", search_only)
    await create_vector_store_from_path(doc, cast("AsyncOpenAI", client))
    assert client.uploads == [("doc.txt", b"safe")]


@pytest.mark.asyncio
async def test_single_file_stays_open_only_during_upload(tmp_path: Path) -> None:
    document = tmp_path / "report.md"
    document.write_bytes(b"approved")
    client = _FakeAsyncOpenAI()
    handles: list[BinaryIO] = []

    async def cancel(file: BinaryIO, purpose: str) -> None:
        handles.append(file)
        assert file.read() == b"approved"
        raise asyncio.CancelledError

    client.files.create = cancel
    with pytest.raises(asyncio.CancelledError):
        await create_vector_store_from_path(str(document), cast("AsyncOpenAI", client))
    assert len(handles) == 1 and handles[0].closed


def test_supported_file_types_contains_common_extensions() -> None:
    """Ensure supported extensions include basic formats."""
    assert ".txt" in SUPPORTED_FILE_TYPES  # noqa: S101
