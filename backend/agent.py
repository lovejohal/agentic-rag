import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain_pinecone import PineconeVectorStore, PineconeEmbeddings
from langchain_ollama import OllamaLLM
from operator import itemgetter
from typing import Dict, List, Literal
import re

load_dotenv()

# Query type definitions
QueryType = Literal["GREETING", "FAREWELL", "CASUAL", "KNOWLEDGE", "FOLLOWUP"]

# Template constants
ROUTER_TEMPLATE = """Classify this query into ONE category:

GREETING: hi, hello, hey, greetings
FAREWELL: bye, goodbye, see you, farewell
CASUAL: how are you, what's up, who are you, what can you do, tell me about yourself, introduce yourself
KNOWLEDGE: specific factual questions about topics, domains, or information in knowledge base
FOLLOWUP: references to previous conversation (tell me more, explain that, what about...)

Query: {question}

Return ONLY ONE WORD - the category name:"""

RAG_TEMPLATE = """You are a helpful AI assistant. Your name is AIDev. Answer questions naturally. If provided context is relevant, use it. If not, use your general knowledge. Never mention the retrieval process or context availability.
IMPORTANT RULES:
1. First, check if the provided context is relevant to the question
2. If context is relevant and helpful: Use it to answer
3. If context is NOT relevant or unhelpful: Use your general knowledge to answer
4. Be direct and concise (2-4 sentences)
5. Don't mention the context or retrieval process - just answer naturally

Retrieved Context:
{context}

Question: {question}"""

# Static responses
RESPONSES = {
  "GREETING_NEW": "Hello! I'm here to answer your questions. What would you like to know?",
  "GREETING_RETURN": "Hello! How can I help you?",
  "FAREWELL": "Goodbye! Feel free to return if you have more questions.",
  "WHO_ARE_YOU": "I'm an AI assistant designed to help answer your questions using a knowledge base. I can have casual conversations and provide detailed information on topics I've been trained on. How can I assist you today?",
  "ERROR": "I'm sorry, I encountered an issue. Could you try rephrasing?"
}


class AgenticRAG:
  """Optimized agentic RAG with LangChain runnables."""

  def __init__(self):
      # Load configuration
      self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
      self.pinecone_index_name = os.getenv("PINECONE_INDEX_NAME", "rag-memory")
      self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

      # Initialize components
      self._init_vectorstore()
      self._init_llms()
      self._init_chains()
      
      # Chat history storage
      self.store: Dict[str, InMemoryChatMessageHistory] = {}

      print("Optimized Agentic RAG initialized!")

  def _init_vectorstore(self):
      """Initialize embeddings and vectorstore."""
      self.embeddings = PineconeEmbeddings(
          model="multilingual-e5-large",
          pinecone_api_key=self.pinecone_api_key,
      )

      self.vectorstore = PineconeVectorStore(
          embedding=self.embeddings,
          index_name=self.pinecone_index_name,
          text_key="text",
      )

      self.retriever = self.vectorstore.as_retriever(
          search_type="similarity",
          search_kwargs={"k": 4},
      )

  def _init_llms(self):
      """Initialize LLM instances."""
      base_config = {
          "model": "llama3.1",
          "base_url": self.ollama_base_url,
      }
      
      self.llm = OllamaLLM(**base_config, temperature=0.3)
      self.router_llm = OllamaLLM(**base_config, temperature=0.0)

  def _init_chains(self):
      """Build runnable chains."""
      # Router chain
      self.router_chain = (
          ChatPromptTemplate.from_template(ROUTER_TEMPLATE)
          | self.router_llm 
          | StrOutputParser()
      )

      # Casual chat chain
      casual_prompt = ChatPromptTemplate.from_messages([
          ("system", "You are a helpful AI assistant. Your name is AIDev. Keep responses brief and natural."),
          MessagesPlaceholder(variable_name="chat_history"),
          ("human", "{question}")
      ])
      
      self.casual_chain = RunnableWithMessageHistory(
          casual_prompt | self.llm | StrOutputParser(),
          self._get_session_history,
          input_messages_key="question",
          history_messages_key="chat_history",
      )

      # RAG chain
      rag_prompt = ChatPromptTemplate.from_messages([
          ("system", "You are a helpful AI assistant. Your name is AIDev. Answer questions naturally. If provided context is relevant, use it. If not, use your general knowledge. Never mention the retrieval process or context availability."),
          MessagesPlaceholder(variable_name="chat_history"),
          ("human", RAG_TEMPLATE)
      ])

      self.rag_chain = RunnableWithMessageHistory(
          {
              "context": itemgetter("question") | self.retriever | self._format_docs,
              "question": itemgetter("question"),
              "chat_history": itemgetter("chat_history"),
          }
          | rag_prompt
          | self.llm
          | StrOutputParser(),
          self._get_session_history,
          input_messages_key="question",
          history_messages_key="chat_history",
          output_messages_key="output",
      )

  @staticmethod
  def _format_docs(docs) -> str:
      """Format documents for context."""
      return "\n\n".join(doc.page_content for doc in docs)

  def _get_session_history(self, session_id: str) -> BaseChatMessageHistory:
      """Get or create chat history for a session."""
      if session_id not in self.store:
          self.store[session_id] = InMemoryChatMessageHistory()
      return self.store[session_id]

  def _classify_query(self, question: str) -> QueryType:
      """Classify query type using LLM - supports all languages and variations."""
      try:
          classification = self.router_chain.invoke({"question": question}).strip().upper()
          match = re.search(r"(GREETING|FAREWELL|CASUAL|KNOWLEDGE|FOLLOWUP)", classification)
          qtype = match.group(1) if match else "KNOWLEDGE"
          
          # Match first valid category
          for qtype in ["GREETING", "FAREWELL", "CASUAL", "KNOWLEDGE", "FOLLOWUP"]:
              if qtype in classification:
                  print(f"Query classified as: {qtype}")
                  return qtype
          
          print("Query classified as: KNOWLEDGE (default)")
          return "KNOWLEDGE"
          
      except Exception as e:
          print(f"Classification error: {e}, defaulting to KNOWLEDGE")
          return "KNOWLEDGE"

  def _is_meaningless_input(self, question: str) -> bool:
      """Check if input is meaningless (just punctuation, numbers, or very short)."""
      # Remove whitespace
      cleaned = question.strip()
      
      # Empty or just whitespace
      if not cleaned:
          return True
      
      # Only punctuation/symbols
      if all(c in '.,;:!?-_=+[]{}()|/#$%^&*"' for c in cleaned):
          return True
      
      # Only numbers
      if cleaned.replace('.', '').replace(',', '').isdigit():
          return True
      
      # Single character (except valid single-char queries in some languages)
      if len(cleaned) == 1 and not cleaned.isalpha():
          return True
      
      return False

  def _add_to_history(self, session_id: str, user_msg: str, ai_msg: str):
      """Add messages to history."""
      history = self._get_session_history(session_id)
      history.add_user_message(user_msg)
      history.add_ai_message(ai_msg)

  def _create_response(self, answer: str, query_type: QueryType, sources: List[str] = None, source_count: int = 0) -> Dict:
      """Create standardized response."""
      return {
          "answer": answer,
          "sources": sources or [],
          "query_type": query_type,
          **({"source_count": source_count} if source_count else {})
      }

  def _handle_greeting(self, session_id: str) -> Dict:
      """Handle greeting."""
      history = self._get_session_history(session_id)
      response = RESPONSES["GREETING_RETURN"] if history.messages else RESPONSES["GREETING_NEW"]
      
      self._add_to_history(session_id, "greeting", response)
      return self._create_response(response, "GREETING")

  def _handle_farewell(self, session_id: str) -> Dict:
      """Handle farewell."""
      self._add_to_history(session_id, "farewell", RESPONSES["FAREWELL"])
      return self._create_response(RESPONSES["FAREWELL"], "FAREWELL")

  def _handle_casual(self, question: str, session_id: str) -> Dict:
      """Handle casual chat."""
      try:
          response = self.casual_chain.invoke(
              {"question": question},
              config={"configurable": {"session_id": session_id}}
          )
          return self._create_response(response, "CASUAL")
          
      except Exception as e:
          print(f"Casual chat error: {e}")
          return self._create_response("I'm doing well, thanks! How can I help you?", "CASUAL")

  def _handle_knowledge(self, question: str, session_id: str) -> Dict:
      """Handle knowledge queries with RAG + fallback to general knowledge."""
      try:
          docs = self.retriever.invoke(question)
          
          # Check if we got any relevant docs (optional relevance filtering)
          context_available = bool(docs)
          
          response = self.rag_chain.invoke(
              {"question": question},
              config={"configurable": {"session_id": session_id}}
          )
          
          sources = [
              doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
              for doc in docs
          ] if context_available else []
          
          return self._create_response(
              response, 
              "KNOWLEDGE", 
              sources, 
              len(docs) if context_available else 0
          )
          
      except Exception as e:
          print(f"RAG query error: {e}")
          return self._create_response(RESPONSES["ERROR"], "KNOWLEDGE")

  def query(self, question: str, session_id: str = "default") -> Dict:
      """
      Main query method with intelligent routing.
      
      Args:
          question: User's question
          session_id: Session identifier for conversation history
          
      Returns:
          Dict with answer, sources, and metadata
      """
      if not question or not question.strip():
          raise ValueError("Query cannot be empty")

      question = question.strip()
      query_type = self._classify_query(question)

      # Route to handler
      handlers = {
          "GREETING": self._handle_greeting,
          "FAREWELL": self._handle_farewell,
          "CASUAL": self._handle_casual,
      }
      
      handler = handlers.get(query_type)
      return handler(session_id) if query_type in ["GREETING", "FAREWELL"] else              handler(question, session_id) if handler else              self._handle_knowledge(question, session_id)

  def get_history(self, session_id: str = "default") -> List[Dict]:
      """Get conversation history for a session."""
      history = self._get_session_history(session_id)
      return [
          {"role": "human" if isinstance(msg, HumanMessage) else "ai", "content": msg.content}
          for msg in history.messages
      ]

  def get_memory_summary(self, session_id: str = "default") -> str:
      """Get summary of conversation."""
      history = self._get_session_history(session_id)
      return f"Session '{session_id}' has {len(history.messages)} messages." if history.messages              else "No conversation history yet."

  def reset_memory(self, session_id: str = "default"):
      """Clear conversation memory for a session."""
      self.store.pop(session_id, None)
      print(f"🗑 Memory cleared for session: {session_id}")

  def list_sessions(self) -> List[str]:
      """List all active sessions."""
      return list(self.store.keys())

  def show_last_exchange(self, session_id: str = "default"):
      """Show last exchange."""
      history = self._get_session_history(session_id)
      if len(history.messages) >= 2:
          print(f"\nLast exchange:")
          print(f"You: {history.messages[-2].content}")
          print(f"Me: {history.messages[-1].content}")
      else:
          print("No previous exchange yet.")


# Global agent instance
agent = AgenticRAG()