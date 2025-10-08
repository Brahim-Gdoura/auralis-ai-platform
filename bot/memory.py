from langchain.memory import ConversationBufferMemory
from db import conversations

class MongoConversationMemory(ConversationBufferMemory):
    def __init__(self, session_id: str):
        super().__init__(memory_key="chat_history", return_messages=True)
        self.session_id = session_id

        # Charger l’historique existant depuis MongoDB
        existing = list(conversations.find({"session_id": session_id}))
        if existing:
            messages = []
            for msg in existing:
                messages.append(f"User: {msg['user_message']}")
                messages.append(f"Bot: {msg['bot_response']}")
            self.chat_memory.add_messages(messages)

    def save_message(self, user_message: str, bot_response: str):
        conversations.insert_one({
            "session_id": self.session_id,
            "user_message": user_message,
            "bot_response": bot_response
        })
