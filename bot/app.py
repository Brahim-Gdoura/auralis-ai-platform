from flask import Flask, request, jsonify
from flask_cors import CORS
from rag_pipeline import build_rag

app = Flask(__name__)
CORS(app)

qa_chain = None

@app.before_request
def initialize():
    global qa_chain
    if qa_chain is None:
        print("Initializing RAG pipeline...")
        qa_chain = build_rag()
        if qa_chain:
            print("RAG pipeline ready!")
        else:
            print("Failed to initialize RAG pipeline")

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        query = data.get('message', '')
        
        if not query:
            return jsonify({'error': 'Message is required'}), 400
        
        if qa_chain is None:
            return jsonify({'error': 'RAG system not initialized'}), 500
        
        response = qa_chain({"query": query})
        
        sources = []
        for doc in response.get("source_documents", []):
            sources.append({
                'content': doc.page_content[:200],
                'metadata': doc.metadata
            })
        
        return jsonify({
            'response': response["result"],
            'sources': sources
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'rag_initialized': qa_chain is not None
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)