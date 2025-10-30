import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
import pickle
from feature_extractor import URLFeatureExtractor

class PhishingModelTrainer:
    """Train and evaluate machine learning models for phishing detection"""
    
    def __init__(self):
        self.feature_extractor = URLFeatureExtractor()
        self.scaler = StandardScaler()
        self.models = {
            'Logistic Regression': None,
            'Random Forest': None
        }
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.results = {}
    
    def prepare_features(self, df):
        """
        Extract features from URLs in the dataframe
        
        Args:
            df: DataFrame with 'url' and 'label' columns
        
        Returns:
            X: Feature matrix
            y: Labels
        """
        print("Extracting features from URLs...")
        features_list = []
        
        for url in df['url']:
            features = self.feature_extractor.extract_features(url)
            features_list.append(features)
        
        # Convert to DataFrame
        X = pd.DataFrame(features_list)
        y = df['label'].values
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def split_and_scale(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into train/test sets and scale features
        
        Args:
            X: Feature matrix
            y: Labels
            test_size: Proportion of test set
            random_state: Random seed
        """
        print(f"Splitting data: {int((1-test_size)*100)}% train, {int(test_size*100)}% test...")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale the features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        print(f"Training samples: {len(self.X_train)}")
        print(f"Testing samples: {len(self.X_test)}")
    
    def train_models(self):
        """Train Logistic Regression and Random Forest models"""
        print("\n" + "="*60)
        print("Training Logistic Regression...")
        print("="*60)
        
        # Logistic Regression
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(self.X_train, self.y_train)
        self.models['Logistic Regression'] = lr
        
        # Cross-validation
        cv_scores_lr = cross_val_score(lr, self.X_train, self.y_train, cv=5)
        print(f"Cross-validation accuracy: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std():.4f})")
        
        print("\n" + "="*60)
        print("Training Random Forest...")
        print("="*60)
        
        # Random Forest
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = rf
        
        # Cross-validation
        cv_scores_rf = cross_val_score(rf, self.X_train, self.y_train, cv=5)
        print(f"Cross-validation accuracy: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")
        
        print("\nModels trained successfully!")
    
    def evaluate_models(self):
        """Evaluate both models on test set"""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        for model_name, model in self.models.items():
            print(f"\n{model_name}:")
            print("-" * 60)
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            cm = confusion_matrix(self.y_test, y_pred)
            
            # Store results
            self.results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'confusion_matrix': cm,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            # Print results
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            print(f"ROC-AUC:   {roc_auc:.4f}")
            print(f"\nConfusion Matrix:")
            print(f"                Predicted")
            print(f"              Legit  Phish")
            print(f"Actual Legit  {cm[0][0]:5d}  {cm[0][1]:5d}")
            print(f"       Phish  {cm[1][0]:5d}  {cm[1][1]:5d}")
    
    def get_feature_importance(self, model_name='Random Forest'):
        """Get feature importance from Random Forest model"""
        if model_name not in self.models:
            return None
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return feature_importance_df
        elif hasattr(model, 'coef_'):
            # For Logistic Regression
            importance = np.abs(model.coef_[0])
            feature_importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return feature_importance_df
        
        return None
    
    def predict_url(self, url, model_name='Random Forest'):
        """
        Predict if a single URL is phishing or legitimate
        
        Args:
            url: URL string
            model_name: Name of the model to use
        
        Returns:
            Dictionary with prediction and probability
        """
        if model_name not in self.models or self.models[model_name] is None:
            return None
        
        # Extract features
        features = self.feature_extractor.extract_features(url)
        X = pd.DataFrame([features])
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Predict
        model = self.models[model_name]
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]
        
        return {
            'prediction': int(prediction),
            'prediction_label': 'Phishing' if prediction == 1 else 'Legitimate',
            'confidence': float(probability[prediction]),
            'phishing_probability': float(probability[1]),
            'legitimate_probability': float(probability[0]),
            'features': features
        }
    
    def save_models(self, filepath='models.pkl'):
        """Save trained models and scaler"""
        data = {
            'models': self.models,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Models saved to {filepath}")
    
    def load_models(self, filepath='models.pkl'):
        """Load trained models and scaler"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.models = data['models']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        print(f"Models loaded from {filepath}")
