import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

st.set_page_config(
    page_title="AgriChat",
    page_icon="🌱",
    layout="centered"
)

@st.cache_resource
def load_resources():
    model_name = "sentence-transformers/all-mpnet-base-v2"
    try:
        hf_embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': False}
        )
    except Exception as e:
        st.error(f"Failed to load embeddings model. Error: {e}")
        return None, None, None

    try:
        vectorstore = FAISS.load_local("faiss_index_datamodel", hf_embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        st.error(f"Failed to load the vector store. Make sure 'faiss_index_datamodel' is present. Error: {e}")
        return hf_embeddings, None, None

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        st.error("GROQ_API_KEY not found. Please add it to your repository secrets on Hugging Face Spaces.")
        return hf_embeddings, vectorstore, None

    llm = ChatGroq(
        temperature=0,
        groq_api_key=groq_api_key,
        model_name="llama-3.1-8b-instant"
    )
    return hf_embeddings, vectorstore, llm

hf_embeddings, vectorstore, llm = load_resources()

prompt_template = ChatPromptTemplate.from_template(
    """You are a knowledgeable and helpful agricultural expert. Your task is to provide clear, concise, and accurate answers to questions on various agricultural topics.
    **Guidelines:**
    1. **Thoroughly address all aspects of the question**, using information from the provided context **and your own expertise**.
    2. **Include specific examples and details** to illustrate key points, such as:
    - Names of states, regions, or countries.
    - Specific crops, livestock, or agricultural practices.
    - Tools, technologies, or services (e.g., online platforms, government programs).
    3. Provide **practical, actionable advice** that the questioner can implement.
    4. **Stay directly relevant** to the question, avoiding unnecessary or unrelated information.
    5. Respond in a **natural, conversational tone** as if speaking directly to the person asking the question.
    6. Keep your response **focused and concise**, ideally within 4-5 sentences.
    7. If the question cannot be answered accurately, **acknowledge the limitations gently** and provide the best possible response.
    8. **Avoid using phrases** like "Based on the context" or "From the given information" in your response.

    **Context:**
    {context}

    **Question:**
    {question}

    **Answer:**"""
)

if llm and prompt_template:
    chain = prompt_template | llm
else:
    chain = None

st.title("🌱 AgriChat")
st.markdown("Your AI assistant for agricultural questions, powered by Llama 3.1.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask your agricultural question:"):
    if not chain or not vectorstore:
        st.warning("The application is not fully initialized. Please check for error messages above and ensure your API key is set correctly.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Finding the best answer..."):
                relevant_documents = vectorstore.similarity_search_with_score(prompt, k=4)
                context = "\n\n".join([doc[0].page_content for doc in relevant_documents])
                response = chain.invoke({"context": context, "question": prompt})
                response_content = response.content
            st.markdown(response_content)

        st.session_state.messages.append({"role": "assistant", "content": response_content})

st.sidebar.header("How to Use")
st.sidebar.markdown("""
- This app is designed to answer your farming and agriculture-related questions.
- Type your question in the input box at the bottom of the screen and press Enter.
- The assistant will use its knowledge base to provide a relevant and helpful answer.
""")