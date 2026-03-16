from flask import Flask, render_template, request, jsonify
from chatbot import responder
import csv
import os
from datetime import datetime

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json["message"]
    bot_response = responder(user_message)
    return jsonify({"response": bot_response})

@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.json
    response = data["response"]
    feedback = data["feedback"]

    file_exists = os.path.isfile("feedback.csv")

    with open("feedback.csv", mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["timestamp","response","feedback"])

        writer.writerow([datetime.now(), response, feedback])

    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(debug=True)