"""
FRAUD DETECTION REST API
Production-ready API for real-time fraud detection
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for web applications

# Global variables for model
MODEL = None
SCALER = None
FEATURE_COLUMNS = None

# ============================================================================
# Feature Engineering (same as training)
# ============================================================================

def engineer_features(df):
    """Engineer features for prediction"""
    # Amount-based features
    df['amount_log'] = np.log1p(df['amount'])
    df['amount_zscore'] = (df['amount'] - df['avg_transaction_amount']) / (df['avg_transaction_amount'] + 1)
    df['is_high_amount'] = (df['amount'] > df.get('amount_threshold', 1000)).astype(int)
    df['is_round_amount'] = (df['amount'] % 10 == 0).astype(int)
    
    # Time-based features
    df['is_night'] = ((df['time_of_day'] >= 22) | (df['time_of_day'] <= 6)).astype(int)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_business_hours'] = ((df['time_of_day'] >= 9) & (df['time_of_day'] <= 17)).astype(int)
    
    # Location-based features
    df['is_far_from_home'] = (df['distance_from_home'] > 50).astype(int)
    df['unusual_location_change'] = (df['distance_from_last_transaction'] > 100).astype(int)
    df['location_velocity'] = df['distance_from_last_transaction'] / (df['time_since_last_transaction'] + 0.1)
    
    # Velocity features
    df['rapid_transactions'] = (df['time_since_last_transaction'] < 1).astype(int)
    df['high_daily_frequency'] = (df['num_transactions_today'] > 5).astype(int)
    df['high_weekly_frequency'] = (df['num_transactions_last_week'] > 15).astype(int)
    
    # Behavioral features
    df['online_without_card'] = ((df['is_online'] == 1) & (df['card_present'] == 0)).astype(int)
    df['international_online'] = ((df['is_international'] == 1) & (df['is_online'] == 1)).astype(int)
    df['new_account'] = (df['account_age_days'] < 90).astype(int)
    
    # Risk score
    df['risk_score'] = (
        df['is_night'] * 2 +
        df['is_far_from_home'] * 3 +
        df['rapid_transactions'] * 3 +
        df['high_daily_frequency'] * 2 +
        df['online_without_card'] * 2 +
        df['is_international'] * 1
    )
    
    return df

# ============================================================================
# API Endpoints
# ============================================================================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': MODEL is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/model/info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if MODEL is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'n_features': len(FEATURE_COLUMNS),
        'features': FEATURE_COLUMNS,
        'model_type': 'RandomForestClassifier',
        'status': 'ready'
    })

@app.route('/predict', methods=['POST'])
def predict_single():
    """
    Predict fraud for a single transaction
    
    Expected JSON format:
    {
        "transaction_id": "TXN12345",
        "amount": 150.00,
        "time_of_day": 14.5,
        "day_of_week": 2,
        "distance_from_home": 10,
        "distance_from_last_transaction": 5,
        "time_since_last_transaction": 24,
        "num_transactions_today": 2,
        "num_transactions_last_week": 8,
        "merchant_category": 2,
        "is_online": 0,
        "card_present": 1,
        "is_international": 0,
        "avg_transaction_amount": 100,
        "account_age_days": 365
    }
    """
    try:
        # Get transaction data
        transaction = request.json
        
        if not transaction:
            return jsonify({'error': 'No transaction data provided'}), 400
        
        # Validate required fields
        required_fields = [
            'amount', 'time_of_day', 'day_of_week', 'distance_from_home',
            'distance_from_last_transaction', 'time_since_last_transaction',
            'num_transactions_today', 'num_transactions_last_week',
            'merchant_category', 'is_online', 'card_present', 
            'is_international', 'avg_transaction_amount', 'account_age_days'
        ]
        
        missing_fields = [field for field in required_fields if field not in transaction]
        if missing_fields:
            return jsonify({
                'error': 'Missing required fields',
                'missing_fields': missing_fields
            }), 400
        
        # Prepare data
        transaction_df = pd.DataFrame([transaction])
        transaction_df = engineer_features(transaction_df)
        
        # Extract features
        X = transaction_df[FEATURE_COLUMNS]
        X_scaled = SCALER.transform(X)
        
        # Predict
        fraud_probability = float(MODEL.predict_proba(X_scaled)[0, 1])
        is_fraud = bool(MODEL.predict(X_scaled)[0])
        
        # Determine risk level
        if fraud_probability >= 0.9:
            risk_level = "CRITICAL"
        elif fraud_probability >= 0.7:
            risk_level = "HIGH"
        elif fraud_probability >= 0.5:
            risk_level = "MEDIUM"
        elif fraud_probability >= 0.3:
            risk_level = "LOW"
        else:
            risk_level = "MINIMAL"
        
        # Prepare response
        response = {
            'transaction_id': transaction.get('transaction_id', 'N/A'),
            'fraud_probability': fraud_probability,
            'is_fraud': is_fraud,
            'risk_level': risk_level,
            'decision': 'BLOCK' if is_fraud else 'APPROVE',
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Processed transaction {transaction.get('transaction_id')}: {response['decision']}")
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error processing transaction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict fraud for multiple transactions
    
    Expected JSON format:
    {
        "transactions": [
            {transaction1},
            {transaction2},
            ...
        ]
    }
    """
    try:
        data = request.json
        transactions = data.get('transactions', [])
        
        if not transactions:
            return jsonify({'error': 'No transactions provided'}), 400
        
        # Process batch
        results = []
        for txn in transactions:
            txn_df = pd.DataFrame([txn])
            txn_df = engineer_features(txn_df)
            
            X = txn_df[FEATURE_COLUMNS]
            X_scaled = SCALER.transform(X)
            
            fraud_prob = float(MODEL.predict_proba(X_scaled)[0, 1])
            is_fraud = bool(MODEL.predict(X_scaled)[0])
            
            results.append({
                'transaction_id': txn.get('transaction_id', 'N/A'),
                'fraud_probability': fraud_prob,
                'is_fraud': is_fraud,
                'decision': 'BLOCK' if is_fraud else 'APPROVE'
            })
        
        return jsonify({
            'total_transactions': len(results),
            'fraud_detected': sum(1 for r in results if r['is_fraud']),
            'results': results,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error processing batch: {str(e)}")
        return jsonify({'error': str(e)}), 500

# ============================================================================
# Load Model on Startup
# ============================================================================

def load_model():
    """Load the trained model"""
    global MODEL, SCALER, FEATURE_COLUMNS
    
    try:
        logger.info("Loading fraud detection model...")
        model_data = joblib.load('fraud_model.pkl')
        
        MODEL = model_data['model']
        SCALER = model_data['scaler']
        FEATURE_COLUMNS = model_data['feature_columns']
        
        logger.info("Model loaded successfully!")
        logger.info(f"Features: {len(FEATURE_COLUMNS)}")
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        logger.error("Please run the training script first to generate 'fraud_model.pkl'")

# ============================================================================
# Run Server
# ============================================================================

if __name__ == '__main__':
    load_model()
    
    print("\n" + "="*80)
    print("FRAUD DETECTION API SERVER")
    print("="*80)
    print("\nEndpoints:")
    print("  GET  /health          - Health check")
    print("  GET  /model/info      - Model information")
    print("  POST /predict         - Single transaction prediction")
    print("  POST /predict/batch   - Batch transaction prediction")
    print("\nStarting server on http://localhost:5000")
    print("="*80 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)