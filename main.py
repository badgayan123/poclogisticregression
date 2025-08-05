import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score
from sklearn.impute import SimpleImputer
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Logistic Regression Analysis Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3498db;
        margin: 0.5rem 0;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">📊 Logistic Regression Analysis Tool</h1>', unsafe_allow_html=True)
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a section:",
        ["Data Upload", "Data Exploration", "Data Preprocessing", "Model Training", "Predictions", "Model Evaluation", "PCA Analysis"]
    )
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'target_column' not in st.session_state:
        st.session_state.target_column = None
    if 'categorical_columns' not in st.session_state:
        st.session_state.categorical_columns = []
    if 'numerical_columns' not in st.session_state:
        st.session_state.numerical_columns = []
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'X_train' not in st.session_state:
        st.session_state.X_train = None
    if 'X_test' not in st.session_state:
        st.session_state.X_test = None
    if 'y_train' not in st.session_state:
        st.session_state.y_train = None
    if 'y_test' not in st.session_state:
        st.session_state.y_test = None
    if 'scaler' not in st.session_state:
        st.session_state.scaler = None
    if 'pca_model' not in st.session_state:
        st.session_state.pca_model = None
    
    if page == "Data Upload":
        data_upload_page()
    elif page == "Data Exploration":
        data_exploration_page()
    elif page == "Data Preprocessing":
        data_preprocessing_page()
    elif page == "Model Training":
        model_training_page()
    elif page == "Predictions":
        predictions_page()
    elif page == "Model Evaluation":
        model_evaluation_page()
    elif page == "PCA Analysis":
        pca_analysis_page()

def data_upload_page():
    st.markdown('<h2 class="section-header">📁 Data Upload</h2>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an Excel or CSV file",
        type=['csv', 'xlsx', 'xls'],
        help="Upload your dataset in CSV or Excel format"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                data = pd.read_csv(uploaded_file)
            else:
                data = pd.read_excel(uploaded_file)
            
            st.session_state.data = data
            
            st.success(f"✅ Data uploaded successfully! Shape: {data.shape}")
            
            # Display basic info
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Dataset Info")
                st.write(f"**Rows:** {data.shape[0]}")
                st.write(f"**Columns:** {data.shape[1]}")
                st.write(f"**Memory Usage:** {data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            with col2:
                st.subheader("Data Types")
                dtype_counts = data.dtypes.value_counts()
                for dtype, count in dtype_counts.items():
                    st.write(f"**{dtype}:** {count} columns")
            
            # Display first few rows
            st.subheader("Preview of the Data")
            st.dataframe(data.head(10))
            
            # Select target variable
            st.markdown('<h3 class="section-header">🎯 Target Variable Selection</h3>', unsafe_allow_html=True)
            
            target_column = st.selectbox(
                "Select the dependent variable (target):",
                data.columns.tolist(),
                help="Choose the column that contains your target values (0 and 1 for binary classification)"
            )
            
            if target_column:
                st.session_state.target_column = target_column
                
                # Display target variable info
                st.subheader("Target Variable Information")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Selected Target:** {target_column}")
                    st.write(f"**Data Type:** {data[target_column].dtype}")
                    st.write(f"**Unique Values:** {data[target_column].nunique()}")
                
                with col2:
                    if data[target_column].dtype in ['object', 'category']:
                        st.write("**Value Counts:**")
                        value_counts = data[target_column].value_counts()
                        st.write(value_counts)
                        
                        # Ask for encoding
                        st.markdown('<h4 class="section-header">🔢 Target Variable Encoding</h4>', unsafe_allow_html=True)
                        st.write("Please specify how to encode your categorical target variable:")
                        
                        unique_values = data[target_column].unique()
                        if len(unique_values) == 2:
                            st.write("**Binary Classification Detected!**")
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                class_0 = st.selectbox("Select value for class 0:", unique_values)
                            with col2:
                                class_1 = st.selectbox("Select value for class 1:", [v for v in unique_values if v != class_0])
                            
                            if st.button("Apply Encoding"):
                                # Create encoded column
                                data_encoded = data.copy()
                                data_encoded[f'{target_column}_encoded'] = data_encoded[target_column].map({class_0: 0, class_1: 1})
                                st.session_state.data = data_encoded
                                st.session_state.target_column = f'{target_column}_encoded'
                                st.success("✅ Target variable encoded successfully!")
                        else:
                            st.warning("⚠️ More than 2 unique values detected. Please ensure this is a binary classification problem.")
                    else:
                        st.write("**Value Counts:**")
                        value_counts = data[target_column].value_counts()
                        st.write(value_counts)
                        
                        if len(value_counts) == 2:
                            st.success("✅ Binary target variable detected!")
                        else:
                            st.warning("⚠️ More than 2 unique values detected. Please ensure this is a binary classification problem.")
                
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")

def data_exploration_page():
    st.markdown('<h2 class="section-header">🔍 Data Exploration</h2>', unsafe_allow_html=True)
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first in the Data Upload section.")
        return
    
    data = st.session_state.data
    
    # Basic statistics
    st.subheader("📊 Basic Statistics")
    st.dataframe(data.describe())
    
    # Missing values analysis
    st.subheader("🔍 Missing Values Analysis")
    missing_data = data.isnull().sum()
    missing_percent = (missing_data / len(data)) * 100
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Missing Values Count:**")
        st.dataframe(pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Missing Percentage': missing_percent.values
        }).sort_values('Missing Count', ascending=False))
    
    with col2:
        if missing_data.sum() > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            missing_percent.plot(kind='bar', ax=ax)
            plt.title('Missing Values Percentage by Column')
            plt.xlabel('Columns')
            plt.ylabel('Missing Percentage')
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.success("✅ No missing values found!")
    
    # Data types and categorical variables
    st.subheader("📋 Data Types Analysis")
    
    categorical_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Remove target column from feature lists
    if st.session_state.target_column:
        if st.session_state.target_column in categorical_cols:
            categorical_cols.remove(st.session_state.target_column)
        if st.session_state.target_column in numerical_cols:
            numerical_cols.remove(st.session_state.target_column)
    
    st.session_state.categorical_columns = categorical_cols
    st.session_state.numerical_columns = numerical_cols
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Categorical Variables:**")
        if categorical_cols:
            for col in categorical_cols:
                st.write(f"- {col}: {data[col].nunique()} unique values")
        else:
            st.write("No categorical variables found.")
    
    with col2:
        st.write("**Numerical Variables:**")
        if numerical_cols:
            for col in numerical_cols:
                st.write(f"- {col}: {data[col].dtype}")
        else:
            st.write("No numerical variables found.")
    
    # Distribution plots
    if numerical_cols:
        st.subheader("📈 Numerical Variables Distribution")
        
        selected_num_col = st.selectbox("Select numerical variable to plot:", numerical_cols)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Histogram
        ax1.hist(data[selected_num_col].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_title(f'Histogram of {selected_num_col}')
        ax1.set_xlabel(selected_num_col)
        ax1.set_ylabel('Frequency')
        
        # Box plot
        ax2.boxplot(data[selected_num_col].dropna())
        ax2.set_title(f'Box Plot of {selected_num_col}')
        ax2.set_ylabel(selected_num_col)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # Correlation matrix for numerical variables
    if len(numerical_cols) > 1:
        st.subheader("🔗 Correlation Matrix")
        
        corr_matrix = data[numerical_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
        plt.title('Correlation Matrix of Numerical Variables')
        plt.tight_layout()
        st.pyplot(fig)

def data_preprocessing_page():
    st.markdown('<h2 class="section-header">🛠️ Data Preprocessing</h2>', unsafe_allow_html=True)
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first in the Data Upload section.")
        return
    
    data = st.session_state.data.copy()
    
    st.subheader("📋 Current Data Shape")
    st.write(f"**Rows:** {data.shape[0]}, **Columns:** {data.shape[1]}")
    
    # Missing value handling
    st.markdown('<h3 class="section-header">🔧 Missing Value Handling</h3>', unsafe_allow_html=True)
    
    missing_data = data.isnull().sum()
    if missing_data.sum() > 0:
        st.write("**Missing values detected. Choose handling strategy:**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            numerical_strategy = st.selectbox(
                "Strategy for numerical variables:",
                ["mean", "median", "drop"],
                help="Choose how to handle missing values in numerical columns"
            )
        
        with col2:
            categorical_strategy = st.selectbox(
                "Strategy for categorical variables:",
                ["most_frequent", "drop"],
                help="Choose how to handle missing values in categorical columns"
            )
        
        if st.button("Apply Missing Value Strategy"):
            # Handle numerical missing values
            if numerical_strategy != "drop":
                num_imputer = SimpleImputer(strategy=numerical_strategy)
                data[st.session_state.numerical_columns] = num_imputer.fit_transform(data[st.session_state.numerical_columns])
            else:
                data = data.dropna(subset=st.session_state.numerical_columns)
            
            # Handle categorical missing values
            if categorical_strategy != "drop":
                cat_imputer = SimpleImputer(strategy=categorical_strategy)
                data[st.session_state.categorical_columns] = cat_imputer.fit_transform(data[st.session_state.categorical_columns])
            else:
                data = data.dropna(subset=st.session_state.categorical_columns)
            
            st.session_state.data = data
            st.success(f"✅ Missing values handled! New shape: {data.shape}")
    else:
        st.success("✅ No missing values to handle!")
    
    # Outlier detection and removal
    st.markdown('<h3 class="section-header">📊 Outlier Detection & Removal</h3>', unsafe_allow_html=True)
    
    if st.session_state.numerical_columns:
        st.write("**Outlier detection for numerical variables:**")
        
        outlier_method = st.selectbox(
            "Select outlier detection method:",
            ["IQR", "Z-Score", "None"],
            help="Choose method to detect and handle outliers"
        )
        
        if outlier_method != "None":
            outlier_threshold = st.slider(
                "Outlier threshold:",
                min_value=1.5,
                max_value=3.0,
                value=1.5,
                step=0.1,
                help="Threshold for outlier detection"
            )
            
            if st.button("Detect and Remove Outliers"):
                original_shape = data.shape
                
                for col in st.session_state.numerical_columns:
                    if outlier_method == "IQR":
                        Q1 = data[col].quantile(0.25)
                        Q3 = data[col].quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - outlier_threshold * IQR
                        upper_bound = Q3 + outlier_threshold * IQR
                        data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]
                    
                    elif outlier_method == "Z-Score":
                        z_scores = np.abs((data[col] - data[col].mean()) / data[col].std())
                        data = data[z_scores < outlier_threshold]
                
                st.session_state.data = data
                removed_rows = original_shape[0] - data.shape[0]
                st.success(f"✅ Outliers removed! {removed_rows} rows removed. New shape: {data.shape}")
    
    # Categorical variable encoding
    st.markdown('<h3 class="section-header">🔢 Categorical Variable Encoding</h3>', unsafe_allow_html=True)
    
    if st.session_state.categorical_columns:
        st.write("**Categorical variables to encode:**")
        for col in st.session_state.categorical_columns:
            st.write(f"- {col}: {data[col].nunique()} unique values")
        
        encoding_method = st.selectbox(
            "Select encoding method:",
            ["Label Encoding", "One-Hot Encoding"],
            help="Choose how to encode categorical variables"
        )
        
        if st.button("Apply Encoding"):
            try:
                if encoding_method == "Label Encoding":
                    label_encoders = {}
                    for col in st.session_state.categorical_columns:
                        le = LabelEncoder()
                        data[col] = le.fit_transform(data[col].astype(str))
                        label_encoders[col] = le
                    st.session_state.label_encoders = label_encoders
                
                elif encoding_method == "One-Hot Encoding":
                    data = pd.get_dummies(data, columns=st.session_state.categorical_columns, drop_first=True)
                    # Update column lists
                    st.session_state.categorical_columns = []
                    st.session_state.numerical_columns = [col for col in data.columns if col != st.session_state.target_column]
                
                st.session_state.data = data
                st.success(f"✅ Categorical variables encoded! New shape: {data.shape}")
                
                # Show preview of encoded data
                st.subheader("Preview of Encoded Data")
                st.dataframe(data.head())
                
            except Exception as e:
                st.error(f"❌ Error encoding categorical variables: {str(e)}")
    else:
        st.write("No categorical variables to encode.")
    
    # Feature scaling
    st.markdown('<h3 class="section-header">⚖️ Feature Scaling</h3>', unsafe_allow_html=True)
    
    if st.session_state.numerical_columns:
        scaling_method = st.selectbox(
            "Select scaling method:",
            ["StandardScaler", "MinMaxScaler", "None"],
            help="Choose method to scale numerical features"
        )
        
        if scaling_method != "None":
            if st.button("Apply Scaling"):
                if scaling_method == "StandardScaler":
                    scaler = StandardScaler()
                    data[st.session_state.numerical_columns] = scaler.fit_transform(data[st.session_state.numerical_columns])
                    st.session_state.scaler = scaler
                
                elif scaling_method == "MinMaxScaler":
                    from sklearn.preprocessing import MinMaxScaler
                    scaler = MinMaxScaler()
                    data[st.session_state.numerical_columns] = scaler.fit_transform(data[st.session_state.numerical_columns])
                    st.session_state.scaler = scaler
                
                st.session_state.data = data
                st.success(f"✅ Features scaled using {scaling_method}!")
    else:
        st.write("No numerical variables to scale.")
    
    # Final data preview
    st.markdown('<h3 class="section-header">📋 Final Preprocessed Data</h3>', unsafe_allow_html=True)
    
    st.write(f"**Final Shape:** {data.shape}")
    st.dataframe(data.head(10))

def model_training_page():
    st.markdown('<h2 class="section-header">🤖 Model Training</h2>', unsafe_allow_html=True)
    
    if st.session_state.data is None or st.session_state.target_column is None:
        st.warning("⚠️ Please complete data upload and preprocessing first.")
        return
    
    data = st.session_state.data
    
    # Prepare features and target
    X = data.drop(columns=[st.session_state.target_column])
    y = data[st.session_state.target_column]
    
    st.subheader("📊 Dataset Split")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        test_size = st.slider(
            "Test set size:",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Percentage of data to use for testing"
        )
    
    with col2:
        random_state = st.number_input(
            "Random state:",
            min_value=0,
            max_value=1000,
            value=42,
            help="Random seed for reproducibility"
        )
    
    with col3:
        stratify_option = st.checkbox(
            "Stratify split",
            value=True,
            help="Ensure balanced class distribution in train/test sets"
        )
    
    if st.button("Split Dataset"):
        if stratify_option:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        st.session_state.X_train = X_train
        st.session_state.X_test = X_test
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test
        
        st.success(f"✅ Dataset split successfully!")
        st.write(f"**Training set:** {X_train.shape[0]} samples")
        st.write(f"**Test set:** {X_test.shape[0]} samples")
        st.write(f"**Features:** {X_train.shape[1]}")
    
    # Model training
    if st.session_state.X_train is not None:
        st.markdown('<h3 class="section-header">🎯 Model Training</h3>', unsafe_allow_html=True)
        
        # Check for non-numeric data
        non_numeric_cols = []
        for col in st.session_state.X_train.columns:
            if not pd.api.types.is_numeric_dtype(st.session_state.X_train[col]):
                non_numeric_cols.append(col)
        
        if non_numeric_cols:
            st.error(f"❌ Non-numeric columns detected: {non_numeric_cols}")
            st.write("Please encode categorical variables in the Data Preprocessing section first.")
            return
        
        # Basic model training
        if st.button("Train Basic Logistic Regression"):
            try:
                model = LogisticRegression(random_state=random_state, max_iter=1000)
                model.fit(st.session_state.X_train, st.session_state.y_train)
                
                # Calculate accuracy
                train_accuracy = model.score(st.session_state.X_train, st.session_state.y_train)
                test_accuracy = model.score(st.session_state.X_test, st.session_state.y_test)
                
                st.session_state.model = model
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Training Accuracy", f"{train_accuracy:.4f}")
                with col2:
                    st.metric("Test Accuracy", f"{test_accuracy:.4f}")
                
                st.success("✅ Basic model trained successfully!")
                
            except Exception as e:
                st.error(f"❌ Error training model: {str(e)}")
                st.write("Please ensure all features are numeric and properly preprocessed.")
        
        # Hyperparameter tuning
        st.markdown('<h3 class="section-header">🔧 Hyperparameter Tuning</h3>', unsafe_allow_html=True)
        
        tuning_method = st.selectbox(
            "Select tuning method:",
            ["Grid Search", "Random Search", "None"],
            help="Choose hyperparameter tuning method"
        )
        
        if tuning_method != "None" and st.button("Perform Hyperparameter Tuning"):
            try:
                with st.spinner("Performing hyperparameter tuning..."):
                    if tuning_method == "Grid Search":
                        param_grid = {
                            'C': [0.001, 0.01, 0.1, 1, 10, 100],
                            'penalty': ['l1', 'l2'],
                            'solver': ['liblinear', 'saga'],
                            'class_weight': [None, 'balanced']
                        }
                        
                        grid_search = GridSearchCV(
                            LogisticRegression(random_state=random_state, max_iter=1000),
                            param_grid,
                            cv=5,
                            scoring='accuracy',
                            n_jobs=-1
                        )
                        
                        grid_search.fit(st.session_state.X_train, st.session_state.y_train)
                    
                    st.session_state.model = grid_search.best_estimator_
                    
                    st.success("✅ Hyperparameter tuning completed!")
                    st.write(f"**Best parameters:** {grid_search.best_params_}")
                    st.write(f"**Best cross-validation score:** {grid_search.best_score_:.4f}")
                    
                    # Plot results
                    results_df = pd.DataFrame(grid_search.cv_results_)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    for penalty in ['l1', 'l2']:
                        penalty_results = results_df[results_df['param_penalty'] == penalty]
                        ax.plot(penalty_results['param_C'], penalty_results['mean_test_score'], 
                               marker='o', label=f'Penalty: {penalty}')
                    
                    ax.set_xscale('log')
                    ax.set_xlabel('C (Regularization Strength)')
                    ax.set_ylabel('Cross-validation Accuracy')
                    ax.set_title('Hyperparameter Tuning Results')
                    ax.legend()
                    ax.grid(True)
                    plt.tight_layout()
                    st.pyplot(fig)
            except Exception as e:
                st.error(f"❌ Error during hyperparameter tuning: {str(e)}")
                st.write("Please ensure all features are numeric and properly preprocessed.")

def predictions_page():
    st.markdown('<h2 class="section-header">🔮 Predictions</h2>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("⚠️ Please train a model first in the Model Training section.")
        return
    
    model = st.session_state.model
    
    st.subheader("📊 Test Set Predictions")
    
    # Make predictions on test set
    y_pred = model.predict(st.session_state.X_test)
    y_pred_proba = model.predict_proba(st.session_state.X_test)[:, 1]
    
    # Display predictions
    results_df = pd.DataFrame({
        'Actual': st.session_state.y_test,
        'Predicted': y_pred,
        'Probability': y_pred_proba
    })
    
    st.dataframe(results_df.head(20))
    
    # Download predictions
    csv = results_df.to_csv(index=False)
    st.download_button(
        label="Download Predictions CSV",
        data=csv,
        file_name="predictions.csv",
        mime="text/csv"
    )
    
    # Individual prediction
    st.subheader("🎯 Individual Prediction")
    
    st.write("Enter values for prediction:")
    
    # Create input form based on features
    feature_values = {}
    
    for i, feature in enumerate(st.session_state.X_test.columns):
        col1, col2 = st.columns(2)
        with col1:
            feature_values[feature] = st.number_input(
                f"{feature}:",
                value=float(st.session_state.X_test[feature].mean()),
                step=0.01
            )
    
    if st.button("Make Prediction"):
        # Create input array
        input_data = np.array([feature_values[feature] for feature in st.session_state.X_test.columns]).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Prediction", "Class 1" if prediction == 1 else "Class 0")
        
        with col2:
            st.metric("Probability", f"{probability:.4f}")
        
        # Visualize probability
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(['Class 0', 'Class 1'], [1-probability, probability], 
                     color=['lightcoral', 'lightblue'])
        ax.set_ylabel('Probability')
        ax.set_title('Prediction Probabilities')
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, prob in zip(bars, [1-probability, probability]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{prob:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        st.pyplot(fig)

def model_evaluation_page():
    st.markdown('<h2 class="section-header">📈 Model Evaluation</h2>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("⚠️ Please train a model first in the Model Training section.")
        return
    
    model = st.session_state.model
    
    # Make predictions
    y_pred = model.predict(st.session_state.X_test)
    y_pred_proba = model.predict_proba(st.session_state.X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(st.session_state.y_test, y_pred)
    
    # Classification report
    st.subheader("📊 Classification Report")
    report = classification_report(st.session_state.y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)
    
    # Confusion Matrix
    st.subheader("🔍 Confusion Matrix")
    
    cm = confusion_matrix(st.session_state.y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    st.pyplot(fig)
    
    # ROC Curve
    st.subheader("📈 ROC Curve")
    
    fpr, tpr, _ = roc_curve(st.session_state.y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc="lower right")
    ax.grid(True)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Feature Importance
    st.subheader("🎯 Feature Importance")
    
    if hasattr(model, 'coef_'):
        feature_importance = pd.DataFrame({
            'Feature': st.session_state.X_test.columns,
            'Coefficient': model.coef_[0]
        }).sort_values('Coefficient', key=abs, ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        bars = ax.barh(feature_importance['Feature'], feature_importance['Coefficient'])
        ax.set_xlabel('Coefficient Value')
        ax.set_title('Feature Importance (Logistic Regression Coefficients)')
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
        # Color bars based on sign
        for bar, coef in zip(bars, feature_importance['Coefficient']):
            if coef > 0:
                bar.set_color('lightblue')
            else:
                bar.set_color('lightcoral')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        st.dataframe(feature_importance)
    
    # Cross-validation scores
    st.subheader("🔄 Cross-Validation Results")
    
    if st.button("Perform Cross-Validation"):
        cv_scores = cross_val_score(model, st.session_state.X_train, st.session_state.y_train, cv=5)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Mean CV Score", f"{cv_scores.mean():.4f}")
        
        with col2:
            st.metric("CV Score Std", f"{cv_scores.std():.4f}")
        
        with col3:
            st.metric("CV Score Range", f"{cv_scores.min():.4f} - {cv_scores.max():.4f}")
        
        # Plot CV scores
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(range(1, 6), cv_scores, marker='o', linewidth=2, markersize=8)
        ax.axhline(y=cv_scores.mean(), color='red', linestyle='--', label=f'Mean: {cv_scores.mean():.3f}')
        ax.set_xlabel('Fold')
        ax.set_ylabel('Accuracy')
        ax.set_title('Cross-Validation Scores')
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)

def pca_analysis_page():
    st.markdown('<h2 class="section-header">🔬 PCA Analysis</h2>', unsafe_allow_html=True)
    
    if st.session_state.X_train is None:
        st.warning("⚠️ Please complete data preprocessing and model training first.")
        return
    
    X_train = st.session_state.X_train
    X_test = st.session_state.X_test
    
    st.subheader("📊 Principal Component Analysis")
    
    # Perform PCA
    n_components = st.slider(
        "Number of components:",
        min_value=2,
        max_value=min(X_train.shape[1], 10),
        value=min(X_train.shape[1], 5),
        help="Number of principal components to extract"
    )
    
    if st.button("Perform PCA"):
        pca = PCA(n_components=n_components)
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)
        
        st.session_state.pca_model = pca
        st.session_state.X_train_pca = X_train_pca
        st.session_state.X_test_pca = X_test_pca
        
        st.success(f"✅ PCA completed! Reduced from {X_train.shape[1]} to {n_components} features.")
        
        # Explained variance
        st.subheader("📈 Explained Variance")
        
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Individual explained variance
        ax1.bar(range(1, n_components + 1), explained_variance_ratio)
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title('Explained Variance by Component')
        ax1.set_xticks(range(1, n_components + 1))
        
        # Cumulative explained variance
        ax2.plot(range(1, n_components + 1), cumulative_variance, marker='o')
        ax2.axhline(y=0.95, color='red', linestyle='--', label='95% Variance')
        ax2.axhline(y=0.90, color='orange', linestyle='--', label='90% Variance')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance')
        ax2.set_title('Cumulative Explained Variance')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Display variance information
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Explained Variance by Component:**")
            for i, var in enumerate(explained_variance_ratio):
                st.write(f"PC{i+1}: {var:.4f} ({var*100:.2f}%)")
        
        with col2:
            st.write("**Cumulative Explained Variance:**")
            for i, var in enumerate(cumulative_variance):
                st.write(f"PC1-PC{i+1}: {var:.4f} ({var*100:.2f}%)")
        
        # Train model with PCA features
        st.subheader("🤖 Model with PCA Features")
        
        if st.button("Train Model with PCA Features"):
            pca_model = LogisticRegression(random_state=42, max_iter=1000)
            pca_model.fit(X_train_pca, st.session_state.y_train)
            
            # Calculate accuracy
            train_accuracy_pca = pca_model.score(X_train_pca, st.session_state.y_train)
            test_accuracy_pca = pca_model.score(X_test_pca, st.session_state.y_test)
            
            # Compare with original model
            original_train_accuracy = st.session_state.model.score(st.session_state.X_train, st.session_state.y_train)
            original_test_accuracy = st.session_state.model.score(st.session_state.X_test, st.session_state.y_test)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Original Model:**")
                st.metric("Training Accuracy", f"{original_train_accuracy:.4f}")
                st.metric("Test Accuracy", f"{original_test_accuracy:.4f}")
            
            with col2:
                st.write("**PCA Model:**")
                st.metric("Training Accuracy", f"{train_accuracy_pca:.4f}")
                st.metric("Test Accuracy", f"{test_accuracy_pca:.4f}")
            
            # Visualize PCA components
            st.subheader("🎨 PCA Visualization")
            
            if n_components >= 2:
                fig, ax = plt.subplots(figsize=(10, 8))
                
                scatter = ax.scatter(X_train_pca[:, 0], X_train_pca[:, 1], 
                                   c=st.session_state.y_train, cmap='viridis', alpha=0.6)
                ax.set_xlabel(f'PC1 ({explained_variance_ratio[0]*100:.1f}% variance)')
                ax.set_ylabel(f'PC2 ({explained_variance_ratio[1]*100:.1f}% variance)')
                ax.set_title('PCA: First Two Principal Components')
                plt.colorbar(scatter, label='Target Class')
                plt.tight_layout()
                st.pyplot(fig)

if __name__ == "__main__":
    main()
