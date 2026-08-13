# from langchain_text_splitters import RecursiveCharacterTextSplitter


# def chunk_documents(
#     documents,
#     chunk_size=500,
#     chunk_overlap=100
# ):
#     """
#     Split documents into smaller chunks.
#     """

#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size,
#         chunk_overlap=chunk_overlap
#     )

#     chunks = text_splitter.split_documents(documents)

#     return chunks














from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import re


# ============================================================
# CHECK WHETHER TEXT LOOKS LIKE A HEADING
# ============================================================

def is_heading(text):

    text = text.strip()

    if not text:
        return False

    # Example:
    # 1 Introduction
    # 2.1 Chemical Reactions
    # 3.2.1 Decomposition
    if re.match(r"^\d+(\.\d+)*\.?\s+\S+", text):
        return True

    # Short lines are likely headings
    if len(text.split()) <= 10 and len(text) < 100:
        return True

    return False


# ============================================================
# SMART CHUNKING
# ============================================================

def smart_chunk_documents(
    documents,
    chunk_size=500,
    chunk_overlap=100
):

    sections = []

    current_title = None
    current_content = []

    start_page = None
    end_page = None

    # ========================================================
    # STEP 1: CREATE SECTIONS USING HEADINGS
    # ========================================================

    for document in documents:

        text = document.page_content.strip()

        if not text:
            continue

        page = document.metadata.get("page")

        # ----------------------------------------------------
        # HEADING FOUND
        # ----------------------------------------------------

        if is_heading(text):

            # Save previous section
            if current_title is not None:

                sections.append(
                    Document(
                        page_content="\n\n".join(current_content),
                        metadata={
                            "title": current_title,
                            "start_page": start_page,
                            "end_page": end_page
                        }
                    )
                )

            # Start new section
            current_title = text
            current_content = []

            start_page = page
            end_page = page

        # ----------------------------------------------------
        # NORMAL TEXT
        # ----------------------------------------------------

        else:

            # Text before first heading
            if current_title is None:

                current_title = "Introduction"
                start_page = page

            current_content.append(text)
            end_page = page

    # ========================================================
    # STEP 2: SAVE FINAL SECTION
    # ========================================================

    if current_title is not None:

        sections.append(
            Document(
                page_content="\n\n".join(current_content),
                metadata={
                    "title": current_title,
                    "start_page": start_page,
                    "end_page": end_page
                }
            )
        )

    # ========================================================
    # STEP 3: SPLIT LARGE SECTIONS
    # ========================================================

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    final_chunks = []

    # ========================================================
    # STEP 4: CREATE FINAL CHUNKS
    # ========================================================

    for section in sections:

        title = section.metadata["title"]

        small_chunks = splitter.split_text(
            section.page_content
        )

        for chunk in small_chunks:

            final_chunks.append(
                Document(
                    page_content=(
                        f"TITLE: {title}\n\n"
                        f"{chunk}"
                    ),
                    metadata=section.metadata.copy()
                )
            )

    return final_chunks