"""
API CLIENT - Test the Fraud Detection API
This script demonstrates how to call the API in production
"""

import requests
import json
import time

# API Configuration
API_URL = "http://localhost:5000"

def test_health():
    """Test if API is running"""
    print("\n" + "="*80)
    print("Testing API Health Check")
    print("="*80)
    
    response = requests.get(f"{API_URL}/health")
    print(f"\nStatus: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    return response.status_code == 200

def test_model_info():
    """Get model information"""
    print("\n" + "="*80)
    print("Getting Model Information")
    print("="*80)
    
    response = requests.get(f"{API_URL}/model/info")
    print(f"\nStatus: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

def test_single_prediction():
    """Test single transaction prediction"""
    print("\n" + "="*80)
    print("Testing Single Transaction Prediction")
    print("="*80)
    
    # Legitimate transaction
    legitimate_txn = {
        "transaction_id": "TXN00001",
        "amount": 75.50,
        "time_of_day": 14.0,
        "day_of_week": 2,
        "distance_from_home": 3,
        "distance_from_last_transaction": 2,
        "time_since_last_transaction": 24,
        "num_transactions_today": 1,
        "num_transactions_last_week": 7,
        "merchant_category": 2,
        "is_online": 0,
        "card_present": 1,
        "is_international": 0,
        "avg_transaction_amount": 80,
        "account_age_days": 730
    }
    
    print("\n📋 Testing LEGITIMATE transaction:")
    print(f"Amount: ${legitimate_txn['amount']}")
    
    start_time = time.time()
    response = requests.post(f"{API_URL}/predict", json=legitimate_txn)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"\n✅ Response ({elapsed:.2f}ms):")
    print(json.dumps(response.json(), indent=2))
    
    # Fraudulent transaction
    fraudulent_txn = {
        "transaction_id": "TXN00002",
        "amount": 1500.00,
        "time_of_day": 3.0,
        "day_of_week": 1,
        "distance_from_home": 300,
        "distance_from_last_transaction": 250,
        "time_since_last_transaction": 0.5,
        "num_transactions_today": 15,
        "num_transactions_last_week": 30,
        "merchant_category": 7,
        "is_online": 1,
        "card_present": 0,
        "is_international": 1,
        "avg_transaction_amount": 65,
        "account_age_days": 30
    }
    
    print("\n📋 Testing SUSPICIOUS transaction:")
    print(f"Amount: ${fraudulent_txn['amount']}")
    
    start_time = time.time()
    response = requests.post(f"{API_URL}/predict", json=fraudulent_txn)
    elapsed = (time.time() - start_time) * 1000
    
    print(f"\n🚨 Response ({elapsed:.2f}ms):")
    print(json.dumps(response.json(), indent=2))

def test_batch_prediction():
    """Test batch transaction prediction"""
    print("\n" + "="*80)
    print("Testing Batch Transaction Prediction")
    print("="*80)
    
    transactions = {
        "transactions": [
            {
                "transaction_id": f"TXN{i:05d}",
                "amount": 50 + i * 10,
                "time_of_day": 14.0,
                "day_of_week": 2,
                "distance_from_home": 5,
                "distance_from_last_transaction": 3,
                "time_since_last_transaction": 12,
                "num_transactions_today": 2,
                "num_transactions_last_week": 8,
                "merchant_category": 2,
                "is_online": 0,
                "card_present": 1,
                "is_international": 0,
                "avg_transaction_amount": 75,
                "account_age_days": 365
            }
            for i in range(5)
        ]
    }
    
    print(f"\n📦 Testing batch of {len(transactions['transactions'])} transactions")
    
    start_time = time.time()
    response = requests.post(f"{API_URL}/predict/batch", json=transactions)
    elapsed = (time.time() - start_time) * 1000
    
    result = response.json()
    
    print(f"\n✅ Batch processed in {elapsed:.2f}ms")
    print(f"Total transactions: {result['total_transactions']}")
    print(f"Fraud detected: {result['fraud_detected']}")
    print(f"\nThroughput: {len(transactions['transactions']) / (elapsed/1000):.0f} transactions/second")

def load_test():
    """Perform a simple load test"""
    print("\n" + "="*80)
    print("Load Testing - Processing 100 Transactions")
    print("="*80)
    
    test_txn = {
        "transaction_id": "LOAD_TEST",
        "amount": 100.00,
        "time_of_day": 14.0,
        "day_of_week": 2,
        "distance_from_home": 5,
        "distance_from_last_transaction": 3,
        "time_since_last_transaction": 12,
        "num_transactions_today": 2,
        "num_transactions_last_week": 8,
        "merchant_category": 2,
        "is_online": 0,
        "card_present": 1,
        "is_international": 0,
        "avg_transaction_amount": 75,
        "account_age_days": 365
    }
    
    num_requests = 100
    response_times = []
    
    print(f"\nSending {num_requests} requests...")
    
    start_time = time.time()
    for i in range(num_requests):
        req_start = time.time()
        response = requests.post(f"{API_URL}/predict", json=test_txn)
        req_time = (time.time() - req_start) * 1000
        response_times.append(req_time)
        
        if (i + 1) % 20 == 0:
            print(f"  Completed: {i+1}/{num_requests}")
    
    total_time = time.time() - start_time
    
    print(f"\n📊 Load Test Results:")
    print(f"  Total requests: {num_requests}")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Throughput: {num_requests/total_time:.2f} requests/second")
    print(f"  Average response time: {sum(response_times)/len(response_times):.2f}ms")
    print(f"  Min response time: {min(response_times):.2f}ms")
    print(f"  Max response time: {max(response_times):.2f}ms")

# ============================================================================
# Main Test Suite
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("FRAUD DETECTION API TEST SUITE")
    print("="*80)
    
    try:
        # Test 1: Health check
        if not test_health():
            print("\n❌ API is not running! Please start the API server first.")
            print("   Run: python fraud_api.py")
            exit(1)
        
        # Test 2: Model info
        test_model_info()
        
        # Test 3: Single predictions
        test_single_prediction()
        
        # Test 4: Batch prediction
        test_batch_prediction()
        
        # Test 5: Load test
        load_test()
        
        print("\n" + "="*80)
        print("✅ ALL TESTS COMPLETED SUCCESSFULLY")
        print("="*80)
        
    except requests.exceptions.ConnectionError:
        print("\n❌ Could not connect to API!")
        print("   Make sure the API server is running:")
        print("   python fraud_api.py")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")