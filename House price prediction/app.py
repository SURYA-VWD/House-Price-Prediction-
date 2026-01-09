from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Load dataset
data = pd.read_csv("data/house.csv")

# Features & target
X = data[['Area', 'Bedrooms', 'Bathrooms', 'Floors']]
y = data['price']

# Train Random Forest model (same as main.py)
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
model.fit(X, y)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    area = int(request.form['Area'])
    bedrooms = int(request.form['Bedrooms'])
    bathrooms = int(request.form['Bathrooms'])
    floors = int(request.form['Floors'])

    input_data = pd.DataFrame(
        [[area, bedrooms, bathrooms, floors]],
        columns=['Area', 'Bedrooms', 'Bathrooms', 'Floors']
    )

    price = model.predict(input_data)[0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted House Price: ₹ {int(price):,}"
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))


