# TWStockSignal 網頁查詢 v1
import sqlite3
from flask import Flask, request, jsonify, render_template
from explain import explain
app = Flask(__name__)
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/api/stock")
def api_stock():
    no = request.args.get("no", "2330")
    con = sqlite3.connect("twstock_demo.db"); con.row_factory = sqlite3.Row
    r = con.execute("SELECT * FROM scores WHERE stock_no=?", (no,)).fetchone()
    if r is None:
        return jsonify({"error": "查無股號"}), 404
    pack = dict(r); pack["explain"] = explain(pack)
    return jsonify(pack)
if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=False)