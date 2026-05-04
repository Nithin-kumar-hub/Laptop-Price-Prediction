# Laptop Price Prediction

This is a machine learning project that predicts laptop prices based on various features such as brand, specifications, and other attributes.

## Project Structure

- `app.py`: Main Flask application for the web interface.
- `dummy_model.py`: Contains the machine learning model logic.
- `laptop_price_data.csv`: Dataset used for training the model.
- `laptop-price-prediction-dataset/`: Additional data files.
- `static/`: Static assets like videos or images.
- `templates/`: HTML templates for the web app.
- `model.pkl`: Serialized machine learning model.
- `columns.pkl`: Pickled columns for data preprocessing.

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/Nithin-kumar-hub/Laptop-Price-Prediction.git
   cd Laptop-Price-Prediction
   ```

2. Install the required dependencies:
   ```
   pip install flask pandas scikit-learn joblib
   ```
   (Note: Adjust based on your Python environment. You may need to create a virtual environment.)

## Usage

1. Run the Flask application:
   ```
   python app.py
   ```

2. Open your web browser and go to `http://127.0.0.1:5000/` to access the application.

3. Input laptop features to get price predictions.

## Model Training

The model is trained using the provided dataset. To retrain or modify the model, refer to `dummy_model.py`.

## Contributing

Feel free to fork the repository and submit pull requests.

## License

This project is open-source. Please check the license file if available.