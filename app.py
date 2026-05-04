from flask import Flask, request, render_template, jsonify
import csv
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

app = Flask(__name__)

DATA_FILE = "laptop_price_data.csv"
CATEGORICAL_FEATURES = ["brand", "model_name", "laptop_type", "condition"]
NUMERIC_FEATURES = ["ram_gb", "storage_gb"]
TARGET_COLUMN = "price"
CONDITION_ORDER = ["Fair", "Good", "Like New", "New"]


def load_training_rows(data_file):
    rows = []
    with open(data_file, "r", newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            rows.append(
                {
                    "brand": row["brand"].strip(),
                    "model_name": row["model_name"].strip(),
                    "laptop_type": row["laptop_type"].strip(),
                    "condition": row["condition"].strip(),
                    "ram_gb": float(row["ram_gb"]),
                    "storage_gb": float(row["storage_gb"]),
                    "price": float(row["price"]),
                }
            )
    if len(rows) < 8:
        raise ValueError("Dataset is too small. Add more rows for stable training.")
    return rows


def prepare_xy(rows):
    x_data = []
    y_data = []
    for row in rows:
        x_data.append(
            {
                "brand": row["brand"],
                "model_name": row["model_name"],
                "laptop_type": row["laptop_type"],
                "condition": row["condition"],
                "ram_gb": row["ram_gb"],
                "storage_gb": row["storage_gb"],
            }
        )
        y_data.append(row[TARGET_COLUMN])
    return x_data, y_data


def build_preprocessor():
    return DictVectorizer(sparse=False)


def train_best_model(rows):
    x_data, y_data = prepare_xy(rows)
    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.25, random_state=42
    )

    model_candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300, random_state=42, min_samples_leaf=1
        ),
    }

    best_pipeline = None
    best_model_name = None
    best_mae = None

    for model_name, model in model_candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        mae = float(mean_absolute_error(y_test, predictions))

        if best_mae is None or mae < best_mae:
            best_mae = mae
            best_pipeline = pipeline
            best_model_name = model_name

    return best_pipeline, best_model_name, best_mae


def monotonic_condition_prices(brand, model_name, laptop_type, ram, storage):
    condition_rank = {name: idx for idx, name in enumerate(CONDITION_ORDER)}
    ordered_conditions = sorted(conditions, key=lambda item: condition_rank.get(item, 999))
    raw_prices = []
    for item_condition in ordered_conditions:
        row = [
            {
                "brand": brand,
                "model_name": model_name,
                "laptop_type": laptop_type,
                "condition": item_condition,
                "ram_gb": ram,
                "storage_gb": storage,
            }
        ]
        raw_prices.append(float(trained_model.predict(row)[0]))

    adjusted_prices = []
    min_step = 500.0
    for idx, price in enumerate(raw_prices):
        if idx == 0:
            adjusted_prices.append(max(0.0, price))
            continue
        # Keep business rule: higher condition should always cost more.
        adjusted_prices.append(max(price, adjusted_prices[idx - 1] + min_step))

    return {cond: price for cond, price in zip(ordered_conditions, adjusted_prices)}


training_rows = load_training_rows(DATA_FILE)
brands = sorted({row["brand"] for row in training_rows})
models = sorted({row["model_name"] for row in training_rows})
laptop_types = sorted({row["laptop_type"] for row in training_rows})
conditions = sorted({row["condition"] for row in training_rows})
ram_options = sorted({int(row["ram_gb"]) for row in training_rows})
storage_options = sorted({int(row["storage_gb"]) for row in training_rows})
brand_to_models = {}
for brand in brands:
    brand_to_models[brand] = sorted(
        {row["model_name"] for row in training_rows if row["brand"] == brand}
    )
brand_to_types = {}
for brand in brands:
    brand_to_types[brand] = sorted(
        {row["laptop_type"] for row in training_rows if row["brand"] == brand}
    )
type_to_models = {}
for laptop_type in laptop_types:
    type_to_models[laptop_type] = sorted(
        {row["model_name"] for row in training_rows if row["laptop_type"] == laptop_type}
    )
brand_type_to_models = {}
for row in training_rows:
    key = f"{row['brand']}|{row['laptop_type']}"
    brand_type_to_models.setdefault(key, set()).add(row["model_name"])
brand_type_to_models = {
    key: sorted(value) for key, value in brand_type_to_models.items()
}
trained_model, selected_model_name, validation_mae = train_best_model(training_rows)
print(f"Selected model: {selected_model_name}, validation MAE: {validation_mae:.2f}")

@app.route('/')
def index():
    return render_template(
        "index.html",
        brands=brands,
        models=models,
        laptop_types=laptop_types,
        conditions=conditions,
        ram_options=ram_options,
        storage_options=storage_options,
        brand_to_models=brand_to_models,
        brand_to_types=brand_to_types,
        type_to_models=type_to_models,
        brand_type_to_models=brand_type_to_models,
    )

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Missing request body."}), 400

    try:
        brand = str(data.get("brand", "")).strip()
        model_name = str(data.get("model_name", "")).strip()
        laptop_type = str(data.get("laptop_type", "")).strip()
        condition = str(data.get("condition", "")).strip()
        ram = float(data.get("ram_gb"))
        storage = float(data.get("storage_gb"))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid dropdown input."}), 400

    if brand not in brands:
        return jsonify({"error": "Unsupported brand selection."}), 400
    if model_name not in models:
        return jsonify({"error": "Unsupported model selection."}), 400
    if laptop_type not in laptop_types:
        return jsonify({"error": "Unsupported laptop type selection."}), 400
    model_pool = brand_type_to_models.get(f"{brand}|{laptop_type}", [])
    if model_name not in model_pool:
        return jsonify({"error": "Selected model does not match selected brand and laptop type."}), 400
    if condition not in conditions:
        return jsonify({"error": "Unsupported condition selection."}), 400
    if int(ram) not in ram_options or int(storage) not in storage_options:
        return jsonify({"error": "Please select RAM and Storage from dropdown options."}), 400

    condition_price_map = monotonic_condition_prices(
        brand, model_name, laptop_type, ram, storage
    )
    prediction = float(condition_price_map[condition])
    return jsonify({"price": round(max(prediction, 0.0), 2)})

if __name__ == '__main__':
    app.run(debug=True)
