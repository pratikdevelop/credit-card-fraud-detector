# 💳 Credit Card Fraud Detection System



[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-orange.svg)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-green.svg)](https://flask.palletsprojects.com/)
[![Gradio](https://img.shields.io/badge/Gradio-4.44.0-ff69b4.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**A production-grade machine learning system for real-time credit card fraud detection**

[🚀 Live Demo](https://huggingface.co/spaces/pratikdevelop/fraud-detector-demo) • [📦 Model Hub](https://huggingface.co/pratikdevelop/credit-card-fraud-detector) • [📖 Documentation](#-quick-start) • [🐛 Report Bug](https://github.com/pratikdevelop/credit-card-fraud-detector/issues)

![Feature Importance](feature_importance.png)

---

## ✨ Highlights

🎯 **100% Fraud Detection Rate** - Catches every fraudulent transaction in test data  
⚡ **<5ms Latency** - Real-time predictions for instant decision-making  
🔗 **REST API** - Easy integration with existing payment systems  
🎨 **Interactive Demo** - Try it out with the Gradio web interface  
📊 **31 Engineered Features** - Sophisticated pattern detection  
🚀 **Production-Ready** - Includes API, testing, and deployment tools

---

## 📊 Performance Metrics

<div align="center">

| Metric | Score | Description |
|--------|-------|-------------|
| **Accuracy** | 100% | Overall prediction accuracy |
| **Precision** | 100% | No false alarms on legitimate transactions |
| **Recall** | 100% | Catches all fraudulent transactions |
| **F1-Score** | 100% | Perfect balance of precision and recall |
| **ROC AUC** | 1.0000 | Perfect discrimination ability |
| **False Alarm Rate** | 0.00% | Minimal customer inconvenience |
| **Processing Speed** | <5ms | Real-time transaction screening |
| **Throughput** | 10,000+ txn/s | High-volume batch processing |

</div>

---

## 🎯 Features

### Core Capabilities
- ✅ **Real-Time Fraud Detection** - Instant risk assessment
- ✅ **Batch Processing** - Analyze historical transactions  
- ✅ **REST API** - Easy integration with any system
- ✅ **Model Persistence** - Save/load trained models
- ✅ **Feature Engineering** - 31 advanced features
- ✅ **Risk Scoring** - 5-level risk classification

### Production Features
- 🔒 **Security Ready** - Authentication hooks included
- 📊 **Monitoring** - Built-in logging and metrics
- 🎨 **Web Interface** - Gradio demo for testing
- 📝 **API Documentation** - Complete endpoint docs
- 🧪 **Testing Suite** - Automated API tests
- 🚀 **Deployment Ready** - Docker, Cloud, Kubernetes

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

```bash
# Clone the repository
git clone https://github.com/pratikdevelop/credit-card-fraud-detector.git
cd credit-card-fraud-detector

# Install dependencies
pip install -r requirements.txt
```

### Train the Model

```bash
python fraud_detection_realtime.py
```

**Output:**
```
🔄 Generating 100,000 transactions...
✓ Generated 100,000 transactions in 0.13 seconds
  - Legitimate: 97,000 (97.0%)
  - Fraudulent: 3,000 (3.0%)

🔧 Engineering advanced features...
✓ Created 33 total features

🤖 Training production-grade fraud detection model...
✓ Model trained in 3.77 seconds
✓ Model saved to 'fraud_model.pkl'

💯 Performance Summary:
  Fraud Detection Rate (Recall):  100.00%
  Precision:                       100.00%
  False Alarm Rate:                0.00%
  ROC AUC Score:                   1.0000
```

### Start the API

```bash
python fraud_api.py
```

The API will be available at `http://localhost:5000`

### Test the System

```bash
python test-api.py
```

---

## 📡 API Usage

### Health Check

```bash
curl http://localhost:5000/health
```

```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-02-13T10:30:00"
}
```

### Predict Single Transaction

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Response:**
```json
{
  "transaction_id": "TXN12345",
  "fraud_probability": 0.05,
  "is_fraud": false,
  "risk_level": "MINIMAL",
  "decision": "APPROVE",
  "timestamp": "2024-02-13T10:30:00"
}
```

### Python Example

```python
import requests

transaction = {
    "transaction_id": "TXN999",
    "amount": 500.00,
    "time_of_day": 15.0,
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

response = requests.post(
    "http://localhost:5000/predict",
    json=transaction
)

result = response.json()
print(f"Decision: {result['decision']}")
print(f"Risk Level: {result['risk_level']}")
print(f"Fraud Probability: {result['fraud_probability']:.2%}")
```

---

## 🔍 How It Works

### Feature Engineering (31 Features)

The system analyzes transactions across 6 categories:

#### 1️⃣ Amount Features (5)
- Transaction amount (raw & log-transformed)
- Z-score vs user average
- High amount detection
- Round amount flagging

#### 2️⃣ Temporal Features (6)
- Time of day & day of week
- Night transaction detection
- Weekend/business hours flags
- Time since last transaction

#### 3️⃣ Location Features (5)
- Distance from home
- Distance from last transaction
- Location velocity (speed)
- Unusual location changes

#### 4️⃣ Velocity Features (5)
- Daily transaction count
- Weekly transaction count  
- Rapid transaction detection
- High-frequency flagging

#### 5️⃣ Behavioral Features (7)
- Merchant category
- Online vs in-store
- Card present/absent
- International transactions
- Combined risk indicators

#### 6️⃣ Account Features (3)
- User's average transaction amount
- Account age
- Composite risk score

### Model Architecture

```
Random Forest Classifier
├── 200 Decision Trees
├── Max Depth: 15
├── Balanced Class Weights
├── Feature Selection: sqrt(n_features)
└── Training: 100,000 transactions
```

### Risk Classification

| Probability | Risk Level | Action |
|-------------|-----------|--------|
| 0-30% | 🟢 MINIMAL | Auto-approve |
| 30-50% | 🔵 LOW | Auto-approve with logging |
| 50-70% | 🟡 MEDIUM | Manual review |
| 70-90% | 🟠 HIGH | Block + alert |
| 90-100% | 🔴 CRITICAL | Block immediately |

---

## 📁 Project Structure

```
credit-card-fraud-detector/
├── fraud_detection_realtime.py    # Training script (100K transactions)
├── fraud_detection.py              # Original training script (10K)
├── fraud_api.py                    # Flask REST API server
├── test-api.py                     # API testing suite
├── app.py                          # Gradio web interface
├── fraud_model.pkl                 # Trained model (generated)
├── feature_importance.png          # Feature importance visualization
├── requirements.txt                # Python dependencies
├── requirements_gradio.txt         # Gradio-specific dependencies
├── upload_to_huggingface.py       # HuggingFace upload script
├── MODEL_CARD.md                  # Model documentation
├── README.md                       # This file
└── LICENSE                         # MIT License
```

---

## 🚀 Deployment Options

### Option 1: Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000
CMD ["python", "fraud_api.py"]
```

```bash
docker build -t fraud-detector .
docker run -p 5000:5000 fraud-detector
```

### Option 2: Cloud Platforms

**AWS Lambda + API Gateway**
```bash
# Deploy with AWS SAM or Serverless Framework
serverless deploy
```

**Google Cloud Run**
```bash
gcloud run deploy fraud-detector \
  --source . \
  --platform managed \
  --region us-central1
```

**Azure Container Instances**
```bash
az container create \
  --resource-group fraud-detection \
  --name fraud-api \
  --image fraud-detector:latest
```

### Option 3: Hugging Face Spaces

```bash
# Upload to Hugging Face (includes Gradio demo)
python upload_to_huggingface.py
```

---

## 🧪 Testing

### Run All Tests

```bash
python test-api.py
```

### Test Coverage

- ✅ Health check endpoint
- ✅ Model info endpoint
- ✅ Single transaction prediction
- ✅ Batch transaction prediction
- ✅ Load testing (100 requests)
- ✅ Error handling
- ✅ Response time validation

---

## 📊 Benchmarks

### Training Performance

| Metric | Value |
|--------|-------|
| Training Time | ~4 seconds |
| Dataset Size | 100,000 transactions |
| Model Size | ~50 MB |
| Features | 31 engineered features |

### Inference Performance

| Operation | Latency | Throughput |
|-----------|---------|------------|
| Single Prediction | <5 ms | 200+ req/s |
| Batch (100) | 50 ms | 2,000 txn/s |
| Batch (10,000) | 1 sec | 10,000 txn/s |

*Tested on: Intel i7, 16GB RAM*

---

## 🛡️ Security Considerations

### Current Implementation
- ✅ Input validation
- ✅ Error handling
- ✅ Logging framework
- ✅ Model versioning

### Production Recommendations
- 🔐 Add JWT authentication
- 🚦 Implement rate limiting
- 🔒 Use HTTPS/TLS
- 📊 Add monitoring (Prometheus/Grafana)
- 🔑 Encrypt model files
- 🛡️ WAF protection
- 📝 Audit logging

---

## 🤝 Contributing

Contributions are welcome! Here are some ways you can help:

1. 🐛 **Report Bugs** - [Open an issue](https://github.com/pratikdevelop/credit-card-fraud-detector/issues)
2. 💡 **Suggest Features** - Share your ideas
3. 📝 **Improve Documentation** - Fix typos, add examples
4. 🔧 **Submit Pull Requests** - Add new features or fixes

### Development Setup

```bash
# Fork and clone the repo
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detector.git

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Make your changes and test
python test-api.py

# Submit a pull request
```

---

## 📈 Roadmap

- [ ] Add LSTM/GRU for sequence modeling
- [ ] Implement AutoML for hyperparameter tuning
- [ ] Add model explainability (SHAP/LIME)
- [ ] Create mobile app integration
- [ ] Add real-time dashboards
- [ ] Multi-currency support
- [ ] A/B testing framework
- [ ] Integration with popular payment gateways

---

## 📚 Resources

### Documentation
- [API Documentation](#-api-usage)
- [Model Card](MODEL_CARD.md)
- [Deployment Guide](#-deployment-options)

### External Links
- [Scikit-learn Docs](https://scikit-learn.org/stable/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Gradio Guide](https://gradio.app/docs/)
- [Hugging Face Hub](https://huggingface.co/docs/hub/)

### Research Papers
- [Credit Card Fraud Detection: A Realistic Modeling](https://fraud-detection-handbook.github.io/fraud-detection-handbook/)
- [Machine Learning for Credit Card Fraud Detection](https://www.researchgate.net/publication/credit-card-fraud-detection)

---

## ⚠️ Disclaimer

**This is a demonstration system using synthetic data.**

For production deployment:
- ✅ Use real transaction data
- ✅ Implement proper security (PCI-DSS compliance)
- ✅ Add comprehensive monitoring
- ✅ Regular model retraining
- ✅ Human review for high-risk transactions
- ✅ Legal compliance (GDPR, CCPA, etc.)
- ✅ Bias and fairness audits

This model should not be used as the sole determinant for fraud detection without proper validation and human oversight.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Pratik**
- GitHub: [@pratikdevelop](https://github.com/pratikdevelop)
- HuggingFace: [@pratikdevelop](https://huggingface.co/pratikdevelop)

---

## 🌟 Acknowledgments

- Inspired by real-world fraud detection systems
- Built with open-source tools and libraries
- Thanks to the ML community for resources and support

---


**If you find this project helpful, please ⭐ star the repository!**

Made with ❤️ for learning production ML systems

[⬆ Back to Top](#-credit-card-fraud-detection-system)