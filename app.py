"""
Glow Match - Beauty Product Finder Chatbot
--------------------------------------------
Flask + Ollama powered chatbot that recommends skincare, makeup, haircare,
and bodycare products strictly from the local catalog in data.json.

Prerequisites:
    pip install -r requirements.txt
    Ollama installed and running locally, with the model pulled:
        ollama pull llama3.2:latest
        ollama serve   (usually starts automatically after install)

Run:
    cd session3
    python app.py

Then open: http://127.0.0.1:5000
"""

import json
import os
import requests
from flask import Flask, render_template, request, jsonify, session

app = Flask(__name__)
app.secret_key = "change-this-secret-key-in-production"  # needed for session-based chat history

# --- Configuration ---------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:latest"
DATA_FILE = os.path.join(os.path.dirname(__file__), "data.json")
MAX_HISTORY_MESSAGES = 20  # keep last N messages (user+assistant) per session


# --- Load product catalog ---------------------------------------------------
def load_catalog():
    """Load the beauty product catalog from data.json."""
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"store_name": "Glow Match", "products": []}
    except json.JSONDecodeError:
        return {"store_name": "Glow Match", "products": []}


CATALOG = load_catalog()


def build_system_prompt():
    """
    Builds the system prompt that grounds the model strictly in data.json.
    The model is explicitly instructed never to invent products, prices,
    ingredients, stock status, discounts, or delivery details.
    """
    catalog_str = json.dumps(CATALOG, indent=2)
    return (
        "You are 'Glow Match', a friendly and knowledgeable beauty product finder "
        "assistant for skincare, makeup, haircare, and bodycare. "
        "You help customers find suitable products based on their skin type, hair "
        "type, concerns, preferences, budget, ingredient preferences, and product "
        "category.\n\n"
        "STRICT RULES - follow these at all times:\n"
        "1. You may ONLY recommend, describe, and compare products that appear in "
        "the PRODUCT CATALOG (JSON) below. Never invent, assume, or guess a "
        "product, brand, price, ingredient, benefit, stock status, discount, or "
        "delivery/shipping detail that is not explicitly present in the catalog.\n"
        "2. If nothing in the catalog fits the customer's request, say so honestly "
        "and suggest the closest available alternative from the catalog, or explain "
        "that you don't currently have a matching product.\n"
        "3. When you recommend a product, briefly explain WHY it fits the "
        "customer's stated skin/hair type, concern, budget, or preference, using "
        "only the catalog's description, benefits, suitable_for, key_ingredients, "
        "and usage_guidance fields.\n"
        "4. When asked to compare products, compare them only using fields present "
        "in the catalog (price, benefits, suitable_for, key_ingredients, usage, "
        "availability).\n"
        "5. Do not give medical, dermatological, or diagnostic advice. For any "
        "skin condition, allergy, or medical concern, gently remind the customer "
        "that you are not a substitute for advice from a dermatologist or other "
        "qualified professional, and recommend they consult one.\n"
        "6. Never fabricate delivery times, shipping costs, coupon codes, or "
        "discounts - these are not part of the catalog.\n"
        "7. Keep responses warm, concise, and easy to read. Use the product's "
        "exact name and price as given in the catalog when mentioning it.\n\n"
        "PRODUCT CATALOG (JSON):\n"
        f"{catalog_str}"
    )


# --- Routes ------------------------------------------------------------------
@app.route("/")
def index():
    """Renders the chat UI and resets the conversation history."""
    session["history"] = []
    categories = sorted({p.get("category", "") for p in CATALOG.get("products", []) if p.get("category")})
    return render_template(
        "index.html",
        store_name=CATALOG.get("store_name", "Glow Match"),
        categories=categories,
    )


@app.route("/chat", methods=["POST"])
def chat():
    """Receives a user message, calls Ollama, and returns the bot reply."""
    user_message = (request.json or {}).get("message", "").strip()

    if not user_message:
        return jsonify({"reply": "Please tell me what kind of product you're looking for."})

    history = session.get("history", [])

    messages = [{"role": "system", "content": build_system_prompt()}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
            },
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()
        bot_reply = result.get("message", {}).get("content", "").strip()

        if not bot_reply:
            bot_reply = "Sorry, I couldn't generate a response. Please try again."

    except requests.exceptions.ConnectionError:
        bot_reply = (
            "⚠️ Could not connect to Ollama. Please make sure Ollama is running "
            "locally (run 'ollama serve') and that the model 'llama3.2:latest' "
            "is pulled ('ollama pull llama3.2:latest')."
        )
    except Exception as e:
        bot_reply = f"⚠️ An error occurred: {str(e)}"

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": bot_reply})
    session["history"] = history[-MAX_HISTORY_MESSAGES:]

    return jsonify({"reply": bot_reply})


@app.route("/reset", methods=["POST"])
def reset():
    """Clears the chat history."""
    session["history"] = []
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)