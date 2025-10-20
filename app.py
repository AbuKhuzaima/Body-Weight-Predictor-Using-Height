import pandas as pd
from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)


data = pd.read_csv('weight.csv')


X = data[['Height']]
y = data['Weight']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


model = LinearRegression()
model.fit(X_train_scaled, y_train)


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        height = float(request.form['height'])
       
        height_scaled = scaler.transform([[height]])
   
        weight_pred = model.predict(height_scaled)[0]
        return render_template('index.html', weight=weight_pred)

if __name__ == '__main__':
    app.run(debug=True)
