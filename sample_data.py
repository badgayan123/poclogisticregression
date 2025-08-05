import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

def create_sample_dataset():
    """
    Create a sample dataset for testing the logistic regression application.
    This dataset simulates a customer churn prediction scenario.
    """
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate synthetic data
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Create feature names
    feature_names = [
        'age', 'income', 'tenure', 'monthly_charges', 'total_charges',
        'contract_length', 'customer_service_calls', 'internet_service',
        'payment_method', 'technical_support'
    ]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    
    # Add some realistic transformations
    df['age'] = np.abs(df['age'] * 10 + 35)  # Age between 25-45
    df['income'] = np.abs(df['income'] * 20000 + 50000)  # Income between 30k-70k
    df['tenure'] = np.abs(df['tenure'] * 5 + 12)  # Tenure between 7-17 months
    df['monthly_charges'] = np.abs(df['monthly_charges'] * 20 + 65)  # Charges between 45-85
    df['total_charges'] = df['monthly_charges'] * df['tenure'] + np.random.normal(0, 100, len(df))
    df['contract_length'] = np.abs(df['contract_length'] * 6 + 12)  # Contract between 6-18 months
    df['customer_service_calls'] = np.abs(df['customer_service_calls'] * 2 + 2)  # Calls between 0-4
    df['internet_service'] = np.abs(df['internet_service'] * 2 + 1)  # Service level 0-3
    df['payment_method'] = np.abs(df['payment_method'] * 2 + 1)  # Payment method 0-3
    df['technical_support'] = np.abs(df['technical_support'] * 2 + 1)  # Support level 0-3
    
    # Add some missing values
    missing_indices = np.random.choice(len(df), size=int(len(df) * 0.05), replace=False)
    df.loc[missing_indices, 'income'] = np.nan
    
    missing_indices = np.random.choice(len(df), size=int(len(df) * 0.03), replace=False)
    df.loc[missing_indices, 'customer_service_calls'] = np.nan
    
    # Add some outliers
    outlier_indices = np.random.choice(len(df), size=int(len(df) * 0.02), replace=False)
    df.loc[outlier_indices, 'monthly_charges'] = df.loc[outlier_indices, 'monthly_charges'] * 3
    
    # Add categorical variables
    df['gender'] = np.random.choice(['Male', 'Female'], size=len(df))
    df['education'] = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], size=len(df))
    df['marital_status'] = np.random.choice(['Single', 'Married', 'Divorced'], size=len(df))
    
    # Add target variable (churn)
    df['churn'] = y
    
    # Add some realistic relationships
    # Higher age, income, and tenure should reduce churn
    # Higher monthly charges and customer service calls should increase churn
    churn_prob = (
        -0.1 * (df['age'] - df['age'].mean()) / df['age'].std() +
        -0.2 * (df['income'] - df['income'].mean()) / df['income'].std() +
        -0.3 * (df['tenure'] - df['tenure'].mean()) / df['tenure'].std() +
        0.4 * (df['monthly_charges'] - df['monthly_charges'].mean()) / df['monthly_charges'].std() +
        0.5 * (df['customer_service_calls'] - df['customer_service_calls'].mean()) / df['customer_service_calls'].std() +
        np.random.normal(0, 0.5, len(df))
    )
    
    # Convert to binary
    df['churn'] = (churn_prob > 0).astype(int)
    
    return df

def create_simple_dataset():
    """
    Create a simpler dataset for quick testing.
    """
    np.random.seed(42)
    
    # Generate simple data
    n_samples = 500
    
    # Features
    age = np.random.normal(35, 10, n_samples)
    income = np.random.normal(50000, 15000, n_samples)
    credit_score = np.random.normal(700, 100, n_samples)
    
    # Target (loan approval)
    loan_approval = (
        (age > 25) & 
        (income > 40000) & 
        (credit_score > 650) &
        (np.random.random(n_samples) > 0.3)
    ).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'credit_score': credit_score,
        'loan_approved': loan_approval
    })
    
    # Add some missing values
    missing_indices = np.random.choice(len(df), size=int(len(df) * 0.05), replace=False)
    df.loc[missing_indices, 'income'] = np.nan
    
    return df

if __name__ == "__main__":
    # Create sample datasets
    print("Creating sample datasets...")
    
    # Complex dataset
    complex_df = create_sample_dataset()
    complex_df.to_csv('customer_churn_data.csv', index=False)
    print(f"✅ Complex dataset saved: customer_churn_data.csv ({complex_df.shape[0]} rows, {complex_df.shape[1]} columns)")
    
    # Simple dataset
    simple_df = create_simple_dataset()
    simple_df.to_csv('loan_approval_data.csv', index=False)
    print(f"✅ Simple dataset saved: loan_approval_data.csv ({simple_df.shape[0]} rows, {simple_df.shape[1]} columns)")
    
    print("\n📊 Dataset Information:")
    print("=" * 50)
    
    print("\nCustomer Churn Dataset:")
    print(f"Shape: {complex_df.shape}")
    print(f"Target variable: 'churn' (0: No, 1: Yes)")
    print(f"Target distribution: {complex_df['churn'].value_counts().to_dict()}")
    print(f"Missing values: {complex_df.isnull().sum().sum()}")
    
    print("\nLoan Approval Dataset:")
    print(f"Shape: {simple_df.shape}")
    print(f"Target variable: 'loan_approved' (0: No, 1: Yes)")
    print(f"Target distribution: {simple_df['loan_approved'].value_counts().to_dict()}")
    print(f"Missing values: {simple_df.isnull().sum().sum()}")
    
    print("\n🎯 Usage Instructions:")
    print("1. Run the logistic regression app: streamlit run logistic_regression_app.py")
    print("2. Upload either dataset in the 'Data Upload' section")
    print("3. Select the target variable ('churn' or 'loan_approved')")
    print("4. Follow the workflow through all sections")
    
    print("\n📁 Files created:")
    print("- customer_churn_data.csv (complex dataset with categorical variables)")
    print("- loan_approval_data.csv (simple dataset for quick testing)") 