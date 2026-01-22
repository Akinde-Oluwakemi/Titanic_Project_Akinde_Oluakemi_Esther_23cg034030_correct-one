
from flask import Flask, render_template, request
import pickle, numpy as np, os

app = Flask(__name__)
model = pickle.load(open("model/titanic_survival_model.pkl","rb"))

@app.route("/", methods=["GET","POST"])
def index():
    prediction=None
    if request.method=="POST":
        data = np.array([[ 
            int(request.form["pclass"]),
            int(request.form["sex"]),
            float(request.form["age"]),
            float(request.form["fare"]),
            int(request.form["embarked"])
        ]])
        prediction = "Survived" if model.predict(data)[0]==1 else "Did Not Survive"
    return render_template("index.html", prediction=prediction)

if __name__=="__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT",5000)))
