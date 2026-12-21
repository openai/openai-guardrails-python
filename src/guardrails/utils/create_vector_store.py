"""Vector store creation helper script.

This script allows users to create vector stores from files or directories
and get the vector store ID for use with the anti-hallucination guardrail.

Usage:
    python create_vector_store.py /path/to/documents
    python create_vector_store.py /path/to/single/file.pdf
"""

import asyncio
import logging
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, cast

from openai import AsyncOpenAI

# Configure logging
# logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Supported file types
SUPPORTED_FILE_TYPES = {
    ".c",
    ".cpp",
    ".cs",
    ".css",
    ".doc",
    ".docx",
    ".go",
    ".html",
    ".java",
    ".js",
    ".json",
    ".md",
    ".pdf",
    ".php",
    ".pptx",
    ".py",
    ".rb",
    ".sh",
    ".tex",
    ".ts",
    ".txt",
}


def _is_link(info: os.stat_result) -> bool:
    # Directory junctions on Windows can redirect traversal just like symlinks.
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _entry_info(path: Path) -> os.stat_result | None:
    """Skip links and descendants that disappear or redirect during traversal."""
    try:
        info = path.lstat()
        # WindowsPath equality folds case even in case-sensitive directories.
        if not _is_link(info) and str(path.resolve(strict=True)) == str(path):
            return info
    except (OSError, RuntimeError):  # Older Python versions raise RuntimeError on link loops.
        pass
    return None


def _candidates(path: Path) -> Iterator[tuple[Path, os.stat_result]]:
    selected = path.lstat()
    if _is_link(selected):
        raise ValueError("Select a regular file or directory instead of a link")
    root = path.resolve(strict=True)
    if not os.path.samestat(selected, root.lstat()):
        raise ValueError("Selected path changed during discovery")
    if not stat.S_ISDIR(selected.st_mode):
        if stat.S_ISREG(selected.st_mode) and root.suffix.lower() in SUPPORTED_FILE_TYPES:
            yield root, selected
        return

    for folder, subdirs, names in os.walk(root):
        directory = Path(folder)
        subdirs[:] = [name for name in subdirs if _entry_info(directory / name) is not None]
        for name in names:
            candidate = directory / name
            if candidate.suffix.lower() not in SUPPORTED_FILE_TYPES:
                continue
            info = _entry_info(candidate)
            if info is not None and stat.S_ISREG(info.st_mode):
                yield candidate, info


def _handle_matches(fd: int, path: Path) -> bool:
    """Compare the OS-reported path of the open handle with the inventory."""
    if sys.platform == "win32":
        import ctypes.wintypes
        import msvcrt

        final_name = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
        final_name.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.LPWSTR, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD]
        final_name.restype = ctypes.wintypes.DWORD
        buffer = ctypes.create_unicode_buffer(32768)
        size = final_name(msvcrt.get_osfhandle(fd), buffer, len(buffer), 0)
        if not size or size >= len(buffer):
            raise OSError("Cannot verify the open document path")
        # GetFinalPathNameByHandleW returns an extended DOS or UNC path.
        expected = str(path)
        if not expected.startswith("\\\\?\\"):
            expected = "\\\\?\\UNC\\" + expected[2:] if expected.startswith("\\\\") else "\\\\?\\" + expected
        return buffer.value == expected

    return Path(os.readlink(f"/proc/self/fd/{fd}")) == path


def _open_by_component(path: Path, flags: int, directory_flags: int) -> int:
    # O_NOFOLLOW only protects the last component of each open.
    parent = os.open(path.anchor, directory_flags)
    try:
        for part in path.parts[1:-1]:
            previous = parent
            parent = os.open(part, directory_flags, dir_fd=previous)
            os.close(previous)
        return os.open(path.name, flags, dir_fd=parent)
    finally:
        os.close(parent)


def _open_document(filename: str, flags: int) -> int:
    """Open an inventory path without trusting its parents across an await."""
    path = Path(filename)
    flags |= getattr(os, "O_NONBLOCK", 0)
    if nofollow_any := getattr(os, "O_NOFOLLOW_ANY", 0):
        return os.open(path, flags | nofollow_any)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    flags |= nofollow
    if os.open in os.supports_dir_fd and nofollow and directory:
        access = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
        try:
            return _open_by_component(path, flags, access | directory | nofollow)
        except PermissionError:
            # A searchable ancestor may not permit opening it for reading.
            pass

    # A path check alone can be raced. Verify the handle before handing it to open().
    if _entry_info(path) is None:
        raise ValueError("Document path changed after discovery")
    fd = os.open(path, flags)
    try:
        if not _handle_matches(fd, path):
            raise ValueError("Document was redirected during opening")
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def _verified_document(path: Path, expected: os.stat_result) -> Iterator[BinaryIO]:
    with open(path, "rb", opener=_open_document) as stream:
        opened = os.fstat(stream.fileno())
        current = _entry_info(path)
        # Check the current path while the stream is pinned. Inodes can be
        # reused across provider calls, so also compare version metadata.
        if (
            current is None
            or not stat.S_ISREG(opened.st_mode)
            or not os.path.samestat(current, opened)
            or not os.path.samestat(expected, opened)
            or expected.st_size != opened.st_size
            or expected.st_mtime_ns != opened.st_mtime_ns
            or expected.st_ctime_ns != opened.st_ctime_ns
        ):
            raise ValueError("Document changed after discovery")
        yield stream


async def create_vector_store_from_path(
    path: str | Path,
    client: AsyncOpenAI,
) -> str:
    """Create a vector store from a file or directory path.

    Select a regular file or directory directly. Directory uploads skip
    symbolic links, special files and documents whose file identity or
    metadata changed after discovery. Use a stable tree during upload.

    Args:
        path: Path to file or directory containing documents.
        client: OpenAI client instance.

    Returns:
        Vector store ID.

    Raises:
        FileNotFoundError: If the path doesn't exist.
        ValueError: If the selected path is a link or no documents can be uploaded.
        Exception: For other OpenAI API errors.
    """
    path = Path(path)

    # Verify eligibility before creating remote resources. Close each handle
    # promptly and verify again at upload because the tree can change meanwhile.
    documents = []
    for candidate, info in _candidates(path):
        try:
            with _verified_document(candidate, info):
                documents.append((candidate, info))
        except (OSError, ValueError):
            continue
    if not documents:
        raise ValueError(f"No supported files found in {path}")

    try:
        # Create vector store
        logger.info(f"Creating vector store from path: {path}")
        vector_store = await client.vector_stores.create(name=f"anti_hallucination_{path.name}")

        logger.info("Found %d files to upload", len(documents))

        # Upload files
        file_ids = []
        for file_path, expected in documents:
            try:
                with _verified_document(file_path, expected) as f:
                    file_result = await client.files.create(file=f, purpose="assistants")
                    file_ids.append(file_result.id)
                    logger.info(f"Uploaded: {file_path.name}")
            except Exception as e:
                logger.warning(f"Failed to create file {file_path}: {e}")

        if not file_ids:
            raise ValueError("No files were successfully uploaded")

        # Add files to vector store
        logger.info("Adding files to vector store...")
        for file_id in file_ids:
            await client.vector_stores.files.create(vector_store_id=vector_store.id, file_id=file_id)

        # Wait for files to be processed
        logger.info("Waiting for files to be processed...")
        while True:
            files = await client.vector_stores.files.list(vector_store_id=vector_store.id)

            # Check if all files are completed
            statuses = [cast(str, file.status) for file in files.data]
            if all(status == "completed" for status in statuses):
                logger.info(f"Vector store created successfully: {vector_store.id}")
                return vector_store.id
            elif any(status == "error" for status in statuses):
                raise Exception("Some files failed to process")

            await asyncio.sleep(1)

    except Exception as e:
        logger.error(f"Error in create_vector_store_from_path: {e}")
        raise


async def main():
    """Main function to create a vector store from command line arguments."""
    if len(sys.argv) != 2:
        print("Usage: python create_vector_store.py <path_to_documents>")
        print("Example: python create_vector_store.py /path/to/documents")
        sys.exit(1)

    path = sys.argv[1]

    try:
        client = AsyncOpenAI()
        vector_store_id = await create_vector_store_from_path(path, client)

        print("\n✅ Vector store created successfully!")
        print(f"Vector Store ID: {vector_store_id}")
        print("\nUse this ID in your anti-hallucination guardrail config:")
        print(f'{{"knowledge_source": "{vector_store_id}"}}')

    except Exception as e:
        logger.error(f"Failed to create vector store: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
