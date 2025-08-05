# 📊 Logistic Regression Analysis Tool

A comprehensive Streamlit web application for logistic regression analysis with advanced features including data preprocessing, model training, evaluation, and visualization.

## 🚀 Features

- **📁 Data Upload**: Support for CSV and Excel files
- **🔍 Data Exploration**: Statistical analysis and visualizations
- **🛠️ Data Preprocessing**: Missing value handling, outlier detection, encoding
- **🤖 Model Training**: Logistic regression with hyperparameter tuning
- **🔮 Predictions**: Individual and batch predictions
- **📈 Model Evaluation**: Confusion matrix, ROC curve, precision, recall, F1-score
- **🔬 PCA Analysis**: Dimensionality reduction and visualization

## 📋 Requirements

- Python 3.8+
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly

## 🛠️ Installation

### Local Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd pythonProject6_Classification_Models
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run main.py
   ```

4. **Open your browser** and go to `http://localhost:8501`

### Streamlit Cloud Deployment

1. **Push your code to GitHub**

2. **Deploy on Streamlit Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Connect your GitHub account
   - Select your repository
   - Set the main file path to `main.py`
   - Click "Deploy"

## 📊 Usage

1. **Upload Data**: Upload your CSV or Excel file
2. **Select Target**: Choose your target variable
3. **Explore Data**: Analyze your dataset
4. **Preprocess**: Handle missing values and encode categorical variables
5. **Train Model**: Train logistic regression with optional hyperparameter tuning
6. **Evaluate**: View confusion matrix, ROC curve, and other metrics
7. **Predict**: Make predictions on new data

## 🎯 Model Evaluation Metrics

- **Accuracy**: Overall prediction accuracy
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of predictions
- **ROC Curve**: Receiver Operating Characteristic curve with AUC

## 📁 Project Structure

```
pythonProject6_Classification_Models/
├── main.py                    # Main Streamlit application
├── requirements.txt           # Python dependencies
├── packages.txt              # System dependencies
├── setup.sh                  # Setup script
├── .streamlit/
│   └── config.toml          # Streamlit configuration
├── README.md                 # Project documentation
├── QUICK_START.md           # Quick start guide
├── customer_churn_data.csv  # Sample dataset
├── loan_approval_data.csv   # Sample dataset
└── sample_data.py           # Sample data generator
```

## 🔧 Configuration

The application includes configuration files for Streamlit Cloud deployment:
- `.streamlit/config.toml`: Streamlit settings
- `packages.txt`: System dependencies
- `setup.sh`: Deployment setup script

## 📈 Sample Datasets

The application includes sample datasets for testing:
- **Customer Churn Data**: Customer retention analysis
- **Loan Approval Data**: Credit risk assessment

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🆘 Support

For issues and questions:
1. Check the documentation
2. Review the quick start guide
3. Open an issue on GitHub

---

**Happy Analyzing! 📊✨** 