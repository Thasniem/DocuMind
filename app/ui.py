
import os

import requests
import streamlit as st

API_URL = os.getenv("DOCUMIND_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 300

st.set_page_config(
    page_title="DocuMind",
    page_icon=":material/auto_awesome:",
    layout="wide",
)


# -----------------------------
# API FUNCTIONS
# -----------------------------

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def get_documents():
    try:
        response = requests.get(
            f"{API_URL}/documents",
            timeout=10
        )
        response.raise_for_status()
        return response.json().get("documents", [])
    except requests.RequestException:
        return None


def format_file_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def file_type_badge_color(file_type):
    return {
        "pdf": "violet",
        "txt": "orange",
    }.get(file_type.lower(), "gray")


# -----------------------------
# HEADER
# -----------------------------

api_online = check_api()

st.title("DocuMind", icon=":material/auto_awesome:")
st.caption("Your documents, ready to answer questions.")

if not api_online:
    st.warning(
        "API unavailable. Start the FastAPI server to use DocuMind.",
        icon=":material/error:",
    )


# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------

st.sidebar.title("DocuMind", icon=":material/auto_awesome:")
st.sidebar.caption("Your personal document assistant")

page = st.sidebar.radio(
    "Workspace",
    [
        "Dashboard",
        "Upload Documents",
        "Manage Documents",
        "Ask DocuMind"
    ]
)

st.sidebar.caption(
    "Powered by FastAPI, FAISS, Sentence Transformers and Ollama"
)


# -----------------------------
# FETCH DOCUMENTS
# -----------------------------

documents = get_documents() if api_online else None


# -----------------------------
# DASHBOARD
# -----------------------------

if page == "Dashboard":

    st.header("Your library", icon=":material/dashboard:")
    st.caption("A quick overview of your indexed documents.")

    if documents is None:
        st.warning(
            "Unable to retrieve document information. Check that the API is running.",
            icon=":material/warning:",
        )
    else:
        total_documents = len(documents)

        total_chunks = sum(
            document["chunk_count"]
            for document in documents
        )

        total_size = sum(
            document["size_bytes"]
            for document in documents
        )

        for column, label, value, icon in zip(
            st.columns(3),
            ("Documents", "Indexed chunks", "Storage used"),
            (
                total_documents,
                total_chunks,
                format_file_size(total_size),
            ),
            (
                ":material/description:",
                ":material/data_object:",
                ":material/storage:",
            ),
        ):
            with column:
                with st.container(border=True):
                    st.metric(label, value, icon=icon)

        st.subheader("Recent documents", icon=":material/schedule:")

        if documents:
            for document in documents[:5]:
                with st.container(border=True):
                    st.markdown(
                        f"**:material/description: {document['filename']}**"
                    )
                    with st.container(horizontal=True):
                        st.badge(
                            document["file_type"].upper(),
                            color=file_type_badge_color(document["file_type"]),
                        )
                        st.badge(
                            f"{document['chunk_count']} chunks",
                            icon=":material/data_object:",
                            color="green",
                        )
                        st.badge(
                            format_file_size(document["size_bytes"]),
                            icon=":material/storage:",
                            color="blue",
                        )
        else:
            st.info(
                "No documents uploaded yet. "
                "Go to Upload Documents to get started."
            )


# -----------------------------
# UPLOAD DOCUMENTS
# -----------------------------

elif page == "Upload Documents":

    st.header("Add to your library", icon=":material/upload_file:")
    st.caption(
        "Upload a PDF or text file to make its contents searchable."
    )

    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Choose a document",
            type=["pdf", "txt"],
            help="Supported formats: PDF and TXT.",
        )

        if uploaded_file is not None:

            st.caption(
                f"Selected: {uploaded_file.name} · "
                f"{format_file_size(uploaded_file.size)}"
            )

            upload_clicked = st.button(
                "Upload and index",
                type="primary",
                icon=":material/cloud_upload:",
                disabled=not api_online,
            )
        else:
            upload_clicked = False

    if uploaded_file is not None and upload_clicked:
        with st.spinner(
            "Extracting text, generating embeddings "
            "and updating the index..."
        ):
            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    },
                    timeout=REQUEST_TIMEOUT
                )

                if response.status_code == 200:
                    result = response.json()

                    st.success(
                        result["message"],
                        icon=":material/check_circle:",
                    )
                    with st.container(border=True):
                        st.markdown(f"**{result['filename']}**")
                        first, second = st.columns(2)
                        first.metric("New chunks", result["chunks_created"])
                        second.metric(
                            "Total indexed chunks",
                            result["total_indexed_chunks"],
                        )

                else:
                    st.error(
                        response.json().get(
                            "detail",
                            "Upload failed."
                        )
                    )

            except requests.RequestException as error:
                st.error(f"Upload request failed: {error}")


# -----------------------------
# MANAGE DOCUMENTS
# -----------------------------

elif page == "Manage Documents":

    st.header("Your documents", icon=":material/folder_open:")
    st.caption("Review indexed files or remove documents you no longer need.")

    if documents is None:
        st.error(
            "Could not retrieve documents. Check that the API is running.",
            icon=":material/error:",
        )

    elif not documents:
        st.info(
            "Your library is empty. Upload a document to get started.",
            icon=":material/info:",
        )

    else:
        st.badge(f"{len(documents)} documents", icon=":material/description:")

        for document in documents:

            with st.container(border=True):

                col1, col2 = st.columns([4, 1], vertical_alignment="center")

                with col1:
                    st.markdown(
                        f"**:material/description: {document['filename']}**"
                    )

                    with st.container(horizontal=True):
                        st.badge(
                            document["file_type"].upper(),
                            color=file_type_badge_color(document["file_type"]),
                        )
                        st.badge(
                            f"{document['chunk_count']} chunks",
                            icon=":material/data_object:",
                            color="green",
                        )
                        st.badge(
                            format_file_size(document["size_bytes"]),
                            icon=":material/storage:",
                            color="blue",
                        )

                with col2:
                    with st.popover(
                        "Delete",
                        icon=":material/delete:",
                    ):
                        st.warning(
                            "This permanently deletes the document "
                            "and its processed chunks."
                        )

                        confirm = st.checkbox(
                            "Confirm deletion",
                            key=f"confirm_{document['document_id']}"
                        )

                        if st.button(
                            "Delete document",
                            key=f"delete_{document['document_id']}",
                            type="primary",
                            icon=":material/delete_forever:",
                            disabled=not confirm
                        ):

                            try:
                                response = requests.delete(
                                    f"{API_URL}/documents/"
                                    f"{document['document_id']}",
                                    timeout=REQUEST_TIMEOUT
                                )

                                if response.status_code == 200:
                                    st.success(
                                        "Document deleted successfully.",
                                        icon=":material/check_circle:",
                                    )
                                    st.rerun()

                                else:
                                    st.error(
                                        response.json().get(
                                            "detail",
                                            "Deletion failed."
                                        )
                                    )

                            except requests.RequestException as error:
                                st.error(
                                    f"Deletion request failed: {error}"
                                )


# -----------------------------
# ASK DOCUMIND
# -----------------------------

elif page == "Ask DocuMind":

    st.header("Ask your documents", icon=":material/forum:")
    st.caption(
        "Get answers grounded in the content you have uploaded."
    )

    if documents is not None and not documents:
        st.warning(
            "Upload at least one document before asking a question.",
            icon=":material/warning:",
        )

    with st.form("ask_documind", border=True):
        question = st.text_area(
            "Your question",
            placeholder="For example: What skills are mentioned in my resume?",
            height=120,
        )
        ask_clicked = st.form_submit_button(
            "Ask DocuMind",
            type="primary",
            icon=":material/arrow_forward:",
            disabled=not api_online,
        )

    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question.")

        elif documents is not None and not documents:
            st.warning("Upload a document first.")

        else:
            with st.spinner(
                "Searching documents and generating an answer..."
            ):
                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={"question": question},
                        timeout=REQUEST_TIMEOUT
                    )

                    if response.status_code == 200:
                        result = response.json()

                        st.subheader("Answer", icon=":material/auto_awesome:")
                        with st.container(border=True):
                            st.markdown(result["answer"])

                    else:
                        st.error(
                            response.json().get(
                                "detail",
                                "Question request failed."
                            )
                        )

                except requests.RequestException as error:
                    st.error(
                        f"Question request failed: {error}"
                    )


# -----------------------------
# FOOTER
# -----------------------------

st.caption(
    "DocuMind · Built with Streamlit, FastAPI, FAISS and Ollama"
)
