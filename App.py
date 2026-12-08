
import streamlit as st
from datetime import datetime

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama

from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found. Check your .env file")
# --------------------------------
# 1. CREATE TOOLS
# --------------------------------

@tool
def calculator(a: float, b: float, operation: str) -> str:
    """Perform addition, subtraction, multiplication or division."""

    if operation == "add":
        result = a + b

    elif operation == "subtract":
        result = a - b

    elif operation == "multiply":
        result = a * b

    elif operation == "divide":
        if b == 0:
            return "Cannot divide by zero."
        result = a / b

    else:
        return "Invalid operation."

    return f"Calculation result: {result}"


@tool
def get_current_datetime() -> str:
    """Get the current local date and time."""

    return datetime.now().astimezone().strftime(
        "%d-%m-%Y %I:%M:%S %p"
    )


# --------------------------------
# 2. CONNECT LOCAL LLM
# --------------------------------
#this is local model
# llm = ChatOllama(
#     model="llama3.2",
#     temperature=0
# )


llm = ChatGroq(
    #model="llama-3.3-70b-versatile",
    model="openai/gpt-oss-120b",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY")
)


# --------------------------------
# 3. CREATE AI AGENT
# --------------------------------

tools = [
    calculator,
    get_current_datetime
]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are a helpful personal AI assistant.

    Instructions:
    1. Answer questions clearly.
    2. Use calculator for mathematical calculations.
    3. Use date time tool when asked for current date or time.
    4. Do not invent tool results.
    5. If you don't know something, say so.
    """
)


# --------------------------------
# 4. STREAMLIT UI
# --------------------------------

st.set_page_config(
    page_title="My First AI Agent",
    page_icon="🤖"
)

st.title("My First AI Agent")
st.caption("Python + LangChain + Groq")


if "messages" not in st.session_state:
    st.session_state.messages = []


# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# User input
question = st.chat_input("Ask your AI agent...")


if question:

    with st.chat_message("user"):
        st.write(question)

    # Prepare conversation
    chat_messages = (
        st.session_state.messages
        + [{"role": "user", "content": question}]
    )

    with st.chat_message("assistant"):

        with st.spinner("Agent is thinking..."):

            try:
                response = agent.invoke({
                    "messages": chat_messages
                })

                answer = response["messages"][-1].content

                st.write(answer)

            except Exception as e:
                answer = f"Error: {str(e)}"
                st.error(answer)

    # Save conversation in session
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# Clear conversation
if st.sidebar.button("New Chat"):

    st.session_state.messages = []

    st.rerun()
