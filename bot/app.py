from flask import Flask, request, jsonify
from rag_pipeline import build_rag_with_memory

app = Flask(__name__)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    query = data.get("query", "")
    session_id = data.get("session_id", None)

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400

    chain, memory = build_rag_with_memory(session_id)

    response = chain({"question": query})
    answer = response["answer"]

    # Sauvegarder dans MongoDB
    memory.save_message(user_message=query, bot_response=answer)

    return jsonify({
        "session_id": session_id,
        "answer": answer
    })
if __name__ == "__main__":
    app.run(port=5005, debug=True)