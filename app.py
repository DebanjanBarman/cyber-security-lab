import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import pickle
from sklearn.metrics import roc_curve

from dataset_generator import PhishingDatasetGenerator
from model_trainer import PhishingModelTrainer
from feature_extractor import URLFeatureExtractor

st.set_page_config(
    page_title="Phishing URL Detection",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🔒 Phishing URL Detection using Machine Learning")
st.markdown("### Lightweight ML Model for Cybersecurity")

@st.cache_resource
def load_or_train_models():
    """Load pre-trained models or train new ones"""
    model_file = 'models.pkl'
    dataset_file = 'dataset.pkl'
    
    if os.path.exists(model_file) and os.path.exists(dataset_file):
        try:
            trainer = PhishingModelTrainer()
            trainer.load_models(model_file)
            
            with open(dataset_file, 'rb') as f:
                saved_data = pickle.load(f)
                df = saved_data['dataset']
                trainer.X_train = saved_data['X_train']
                trainer.X_test = saved_data['X_test']
                trainer.y_train = saved_data['y_train']
                trainer.y_test = saved_data['y_test']
            
            trainer.evaluate_models()
            
            return trainer, df
        except:
            pass
    
    # Train new models
    with st.spinner("Training models... This may take a minute."):
        generator = PhishingDatasetGenerator()
        df = generator.generate_dataset(n_samples=1000, balance_ratio=0.5)
        
        trainer = PhishingModelTrainer()
        X, y = trainer.prepare_features(df)
        trainer.split_and_scale(X, y)
        trainer.train_models()
        trainer.evaluate_models()
        trainer.save_models(model_file)
        
        with open(dataset_file, 'wb') as f:
            pickle.dump({
                'dataset': df,
                'X_train': trainer.X_train,
                'X_test': trainer.X_test,
                'y_train': trainer.y_train,
                'y_test': trainer.y_test
            }, f)
    
    return trainer, df

trainer, dataset = load_or_train_models()

tabs = st.tabs(["🎯 URL Testing", "📊 Model Performance", "📁 Dataset Info", "ℹ️ About"])

with tabs[0]:
    st.header("Test a URL for Phishing")
    st.markdown("Enter a URL below to check if it's potentially phishing or legitimate.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        url_input = st.text_input(
            "URL to test:",
            placeholder="https://example.com/login",
            help="Enter a complete URL including http:// or https://"
        )
        
        model_choice = st.selectbox(
            "Select Model:",
            options=["Random Forest", "Logistic Regression"],
            index=0
        )
        
        test_button = st.button("🔍 Analyze URL", type="primary")
    
    with col2:
        st.markdown("#### Sample URLs to Test")
        st.markdown("**Legitimate:**")
        st.code("https://www.google.com", language=None)
        st.code("https://www.github.com", language=None)
        
        st.markdown("**Suspicious:**")
        st.code("http://paypal-verify.tk/login", language=None)
        st.code("http://192.168.1.1/admin", language=None)
    
    if test_button and url_input:
        with st.spinner("Analyzing URL..."):
            result = trainer.predict_url(url_input, model_choice)
            
            if result:
                st.markdown("---")
                st.subheader("Analysis Result")
                
                col1, col2, col3 = st.columns(3)
                
                prediction_label = result['prediction_label']
                confidence = result['confidence']
                
                if prediction_label == 'Phishing':
                    color = "red"
                    icon = "🚨"
                else:
                    color = "green"
                    icon = "✅"
                
                with col1:
                    st.metric("Prediction", f"{icon} {prediction_label}")
                
                with col2:
                    st.metric("Confidence", f"{confidence*100:.1f}%")
                
                with col3:
                    st.metric("Model Used", model_choice)
                
                st.markdown("---")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Probability Distribution")
                    prob_df = pd.DataFrame({
                        'Class': ['Legitimate', 'Phishing'],
                        'Probability': [
                            result['legitimate_probability'],
                            result['phishing_probability']
                        ]
                    })
                    
                    fig = px.bar(
                        prob_df,
                        x='Class',
                        y='Probability',
                        color='Class',
                        color_discrete_map={'Legitimate': 'green', 'Phishing': 'red'},
                        text='Probability'
                    )
                    fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
                    fig.update_layout(
                        showlegend=False,
                        yaxis_title="Probability",
                        yaxis_range=[0, 1.1],
                        height=300
                    )
                    st.plotly_chart(fig, width='stretch')
                
                with col2:
                    st.markdown("#### Extracted Features")
                    features = result['features']
                    
                    key_features = {
                        'URL Length': features['url_length'],
                        'Has HTTPS': '✓' if features['has_https'] else '✗',
                        'Has IP Address': '✓' if features['has_ip'] else '✗',
                        'Suspicious Keywords': features['num_suspicious_keywords'],
                        'Suspicious TLD': '✓' if features['has_suspicious_tld'] else '✗',
                        'Number of Dots': features['num_dots'],
                        'Digit Ratio': f"{features['digit_ratio']:.2%}",
                        'Has @ Symbol': '✓' if features['has_at_symbol'] else '✗',
                    }
                    
                    feature_df = pd.DataFrame(
                        list(key_features.items()),
                        columns=['Feature', 'Value']
                    )
                    st.dataframe(feature_df, width='stretch', hide_index=True)
                
                if prediction_label == 'Phishing':
                    st.error("""
                    ⚠️ **Warning**: This URL shows characteristics of a phishing attempt. 
                    - Do not enter sensitive information
                    - Do not download files from this site
                    - Report this URL if received in email
                    """)
                else:
                    st.success("""
                    ✅ **This URL appears legitimate** based on our analysis. 
                    However, always exercise caution and verify the sender.
                    """)

with tabs[1]:
    st.header("Model Performance Analysis")
    
    st.markdown("""
    This section shows comprehensive evaluation metrics for both machine learning models
    trained on the phishing detection dataset.
    """)
    
    model_tabs = st.tabs(["📈 Metrics Comparison", "🎯 Confusion Matrix", "📉 ROC Curve", "🔍 Feature Importance"])
    
    with model_tabs[0]:
        st.subheader("Performance Metrics Comparison")
        
        metrics_data = []
        for model_name in ['Logistic Regression', 'Random Forest']:
            if model_name in trainer.results:
                res = trainer.results[model_name]
                metrics_data.append({
                    'Model': model_name,
                    'Accuracy': res['accuracy'],
                    'Precision': res['precision'],
                    'Recall': res['recall'],
                    'F1-Score': res['f1_score'],
                    'ROC-AUC': res['roc_auc']
                })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("#### Metrics Table")
            st.dataframe(
                metrics_df.style.format({
                    'Accuracy': '{:.4f}',
                    'Precision': '{:.4f}',
                    'Recall': '{:.4f}',
                    'F1-Score': '{:.4f}',
                    'ROC-AUC': '{:.4f}'
                }).background_gradient(cmap='RdYlGn', subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']),
                width='stretch',
                hide_index=True
            )
        
        with col2:
            st.markdown("#### Visual Comparison")
            metrics_melted = metrics_df.melt(
                id_vars='Model',
                var_name='Metric',
                value_name='Score'
            )
            
            fig = px.bar(
                metrics_melted,
                x='Metric',
                y='Score',
                color='Model',
                barmode='group',
                color_discrete_map={
                    'Logistic Regression': '#636EFA',
                    'Random Forest': '#EF553B'
                }
            )
            fig.update_layout(
                yaxis_range=[0, 1.1],
                height=400,
                yaxis_title="Score"
            )
            st.plotly_chart(fig, width='stretch')
        
        st.markdown("---")
        st.markdown("""
        **Metrics Explanation:**
        - **Accuracy**: Overall correctness of the model
        - **Precision**: Of all URLs predicted as phishing, how many are actually phishing
        - **Recall**: Of all actual phishing URLs, how many we correctly identified
        - **F1-Score**: Harmonic mean of precision and recall
        - **ROC-AUC**: Area under the ROC curve (higher = better discrimination)
        """)
    
    with model_tabs[1]:
        st.subheader("Confusion Matrices")
        
        col1, col2 = st.columns(2)
        
        for idx, model_name in enumerate(['Logistic Regression', 'Random Forest']):
            if model_name in trainer.results:
                cm = trainer.results[model_name]['confusion_matrix']
                
                fig = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=['Legitimate', 'Phishing'],
                    y=['Legitimate', 'Phishing'],
                    text=cm,
                    texttemplate='%{text}',
                    textfont={"size": 20},
                    colorscale='Blues',
                    showscale=True
                ))
                
                fig.update_layout(
                    title=f'{model_name}',
                    xaxis_title='Predicted',
                    yaxis_title='Actual',
                    height=400
                )
                
                if idx == 0:
                    col1.plotly_chart(fig, width='stretch')
                else:
                    col2.plotly_chart(fig, width='stretch')
        
        st.markdown("""
        **Understanding the Matrix:**
        - **True Negatives (Top-Left)**: Legitimate URLs correctly identified
        - **False Positives (Top-Right)**: Legitimate URLs incorrectly flagged as phishing
        - **False Negatives (Bottom-Left)**: Phishing URLs that slipped through
        - **True Positives (Bottom-Right)**: Phishing URLs correctly caught
        """)
    
    with model_tabs[2]:
        st.subheader("ROC Curves")
        
        fig = go.Figure()
        
        colors = {'Logistic Regression': '#636EFA', 'Random Forest': '#EF553B'}
        
        for model_name in ['Logistic Regression', 'Random Forest']:
            if model_name in trainer.results:
                y_pred_proba = trainer.results[model_name]['y_pred_proba']
                fpr, tpr, _ = roc_curve(trainer.y_test, y_pred_proba)
                auc = trainer.results[model_name]['roc_auc']
                
                fig.add_trace(go.Scatter(
                    x=fpr,
                    y=tpr,
                    name=f'{model_name} (AUC = {auc:.4f})',
                    mode='lines',
                    line=dict(color=colors[model_name], width=3)
                ))
        
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            name='Random Classifier',
            mode='lines',
            line=dict(color='gray', dash='dash', width=2)
        ))
        
        fig.update_layout(
            title='Receiver Operating Characteristic (ROC) Curve',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=500,
            legend=dict(x=0.6, y=0.1)
        )
        
        st.plotly_chart(fig, width='stretch')
        
        st.markdown("""
        **ROC Curve Interpretation:**
        - The ROC curve shows the trade-off between true positive rate and false positive rate
        - The closer the curve is to the top-left corner, the better the model
        - AUC (Area Under Curve) of 1.0 is perfect, 0.5 is random guessing
        - Our models significantly outperform random classification
        """)
    
    with model_tabs[3]:
        st.subheader("Feature Importance")
        
        model_choice_fi = st.selectbox(
            "Select model to view feature importance:",
            options=["Random Forest", "Logistic Regression"],
            key="fi_model"
        )
        
        importance_df = trainer.get_feature_importance(model_choice_fi)
        
        if importance_df is not None:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = px.bar(
                    importance_df.head(15),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title=f'Top 15 Most Important Features - {model_choice_fi}',
                    labels={'importance': 'Importance Score', 'feature': 'Feature'}
                )
                fig.update_layout(height=500, yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, width='stretch')
            
            with col2:
                st.markdown("#### Feature Rankings")
                st.dataframe(
                    importance_df.style.format({'importance': '{:.4f}'}),
                    width='stretch',
                    hide_index=True,
                    height=500
                )
        
        st.markdown("""
        **Feature Importance Insights:**
        - Shows which URL characteristics are most influential in detecting phishing
        - Higher importance means the feature has more impact on the prediction
        - Understanding these helps explain why certain URLs are flagged
        """)

with tabs[2]:
    st.header("Dataset Information")
    
    generator = PhishingDatasetGenerator()
    dataset_info = generator.get_dataset_info(dataset)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", dataset_info['total_samples'])
    
    with col2:
        st.metric("Phishing URLs", dataset_info['phishing_samples'])
    
    with col3:
        st.metric("Legitimate URLs", dataset_info['legitimate_samples'])
    
    with col4:
        st.metric("Phishing Ratio", f"{dataset_info['phishing_ratio']:.1%}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Class Distribution")
        
        class_counts = pd.DataFrame({
            'Class': ['Legitimate', 'Phishing'],
            'Count': [dataset_info['legitimate_samples'], dataset_info['phishing_samples']]
        })
        
        fig = px.pie(
            class_counts,
            values='Count',
            names='Class',
            color='Class',
            color_discrete_map={'Legitimate': 'green', 'Phishing': 'red'},
            hole=0.4
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Sample URLs from Dataset")
        
        sample_size = st.slider("Number of samples to display:", 5, 20, 10)
        
        sample_df = dataset.sample(n=sample_size)[['url', 'label']].copy()
        sample_df['label'] = sample_df['label'].map({0: 'Legitimate', 1: 'Phishing'})
        sample_df = sample_df.rename(columns={'url': 'URL', 'label': 'Label'})
        
        st.dataframe(sample_df, width='stretch', hide_index=True)
    
    st.markdown("---")
    st.markdown("""
    **Dataset Details:**
    - The dataset is generated using a curated list of legitimate and phishing URLs
    - Legitimate URLs include well-known trusted websites
    - Phishing URLs contain common phishing patterns and characteristics
    - The dataset is balanced (50-50 split) to ensure fair model training
    - Train/Test split: 80/20 with stratification to maintain class balance
    """)

with tabs[3]:
    st.header("About This Project")
    
    st.markdown("""
    ## 🎯 Objective
    Build a lightweight machine learning model that can distinguish between phishing and legitimate website URLs
    using only URL characteristics, without needing to visit the actual website.
    
    ## 🔬 Approach
    
    ### 1. Feature Engineering
    We extract 20 features from each URL:
    - **Structural Features**: Length, number of dots, slashes, hyphens
    - **Security Indicators**: HTTPS, IP address presence, suspicious TLD
    - **Content Features**: Digit ratio, suspicious keywords, special characters
    - **Domain Analysis**: Subdomain count, URL shortening services
    
    ### 2. Machine Learning Models
    Two lightweight classifiers are trained and compared:
    - **Logistic Regression**: Fast, interpretable linear model
    - **Random Forest**: Ensemble method with better feature interactions
    
    ### 3. Evaluation Metrics
    Models are evaluated using:
    - Accuracy, Precision, Recall, F1-Score
    - ROC-AUC curve
    - Confusion matrix analysis
    - 5-fold cross-validation
    
    ## 💡 Significance
    
    **Why This Matters:**
    - Phishing is one of the most common cyber-attacks
    - Tricks users into revealing credentials, financial information
    - Costs billions in fraud damages annually
    
    **Real-World Applications:**
    - Email gateway filtering
    - Browser extensions for real-time protection
    - Security awareness training tools
    - SOC (Security Operations Center) automation
    
    **Benefits of Lightweight ML:**
    - Can run on edge devices (browsers, email clients)
    - Fast prediction (milliseconds)
    - No need to visit suspicious URLs
    - Works offline after training
    
    ## 🛠️ Implementation
    
    **Technology Stack:**
    - **Framework**: Streamlit for web interface
    - **ML Library**: scikit-learn
    - **Visualization**: Plotly, Seaborn
    - **Feature Extraction**: tldextract, urllib
    
    **Model Training:**
    - Dataset: 1,000 samples (50% phishing, 50% legitimate)
    - Train/Test Split: 80/20
    - Feature Scaling: StandardScaler
    - Cross-Validation: 5-fold CV
    
    ## 📊 Key Findings
    
    Both models achieve high accuracy in detecting phishing URLs:
    - Most important features: URL length, suspicious keywords, TLD analysis
    - Random Forest typically shows better recall (catches more phishing)
    - Logistic Regression offers faster inference and interpretability
    
    ## 🔮 Future Enhancements
    
    - Batch URL analysis
    - Model retraining with custom datasets
    - Integration with threat intelligence feeds
    - Multi-language support
    - PDF report generation
    - API endpoint for integration
    
    ## 👨‍💻 Created By
    
    This is a demonstration project showcasing machine learning for cybersecurity.
    The models are trained on synthetic and curated data for educational purposes.
    
    **Always exercise caution online and use multiple layers of security!**
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 🔒 Phishing Detection ML

**Quick Stats:**
- 2 ML Models Trained
- 20 Features Extracted
- 1,000 Training Samples
- Real-time Prediction

**Navigation:**
- 🎯 Test individual URLs
- 📊 View model metrics
- 📁 Explore dataset
- ℹ️ Learn more

**Security Tip:**
Always verify the sender and domain
before clicking links or entering
credentials!
""")
