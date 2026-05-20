
from flask import Flask, jsonify
import json

app = Flask(__name__)

@app.route("/api/forecast")
def forecast():

    try:

        with open("predictions.json") as f:

            data = json.load(f)

        return jsonify(data)

    except:

        return jsonify({
            "message": "No predictions yet"
        })

if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000)

