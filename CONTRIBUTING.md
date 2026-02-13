# Contributing to Credit Card Fraud Detection System

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## 🤝 Ways to Contribute

### 1. Report Bugs
- Use the GitHub issue tracker
- Describe the bug in detail
- Include steps to reproduce
- Share your environment details (OS, Python version)

### 2. Suggest Features
- Open an issue with the `enhancement` label
- Clearly describe the feature and its benefits
- Discuss implementation approach

### 3. Improve Documentation
- Fix typos and grammar
- Add examples and clarifications
- Update outdated information
- Translate documentation

### 4. Submit Code
- Fix bugs
- Add new features
- Improve performance
- Add tests

## 🚀 Getting Started

### 1. Fork the Repository

```bash
# Click "Fork" on GitHub, then:
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detector.git
cd credit-card-fraud-detector
```

### 2. Set Up Development Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install black flake8 pytest
```

### 3. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/bug-description
```

## 📝 Coding Guidelines

### Python Style
- Follow PEP 8 style guide
- Use Black for code formatting: `black .`
- Run flake8 for linting: `flake8 .`
- Maximum line length: 88 characters (Black default)

### Code Quality
- Write clear, descriptive variable names
- Add docstrings to functions and classes
- Keep functions focused and small
- Comment complex logic

### Example

```python
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features for fraud detection model.
    
    Args:
        df: DataFrame containing raw transaction data
        
    Returns:
        DataFrame with engineered features added
        
    Example:
        >>> df = pd.DataFrame({'amount': [100, 200]})
        >>> df_engineered = engineer_features(df)
    """
    # Amount-based features
    df['amount_log'] = np.log1p(df['amount'])
    
    return df
```

### Testing
- Write tests for new features
- Ensure all tests pass before submitting
- Run tests: `python test-api.py`

## 📤 Submitting Changes

### 1. Commit Your Changes

```bash
# Stage changes
git add .

# Commit with descriptive message
git commit -m "Add feature: transaction velocity detection"
```

### Commit Message Format

```
<type>: <subject>

<body>

<footer>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting)
- `refactor`: Code refactoring
- `test`: Adding tests
- `chore`: Maintenance tasks

**Example:**
```
feat: Add XGBoost model option

Implement XGBoost as an alternative to Random Forest
for fraud detection. Includes hyperparameter tuning
and performance comparison.

Closes #42
```

### 2. Push to Your Fork

```bash
git push origin feature/your-feature-name
```

### 3. Create Pull Request

1. Go to your fork on GitHub
2. Click "New Pull Request"
3. Fill in the PR template:
   - Description of changes
   - Issue it fixes (if any)
   - Testing performed
   - Screenshots (if UI changes)

## 🔍 Code Review Process

1. **Automated Checks**: CI/CD runs tests automatically
2. **Maintainer Review**: A maintainer will review your PR
3. **Feedback**: Address any requested changes
4. **Approval**: Once approved, your PR will be merged

## 🐛 Bug Reports

### Before Submitting
- Check if the bug is already reported
- Try to reproduce with the latest version
- Test with a fresh environment

### Bug Report Template

```markdown
## Bug Description
Clear description of the bug

## Steps to Reproduce
1. Run command X
2. Input data Y
3. See error Z

## Expected Behavior
What should happen

## Actual Behavior
What actually happens

## Environment
- OS: [e.g., Windows 10, Ubuntu 20.04]
- Python Version: [e.g., 3.9.5]
- Package Versions: [paste requirements.txt]

## Error Logs
```
Paste error logs here
```

## Additional Context
Any other relevant information
```

## 💡 Feature Requests

### Feature Request Template

```markdown
## Problem
Describe the problem this feature would solve

## Proposed Solution
Describe your proposed solution

## Alternatives Considered
Other solutions you've thought about

## Implementation Ideas
Technical approach (optional)

## Benefits
Who benefits and how
```

## 📋 Checklist Before Submitting PR

- [ ] Code follows project style guidelines
- [ ] Code is properly commented
- [ ] Documentation updated (if needed)
- [ ] Tests added/updated
- [ ] All tests pass
- [ ] No new warnings
- [ ] Commit messages are clear
- [ ] PR description is complete

## 🎯 Priority Areas

Current focus areas for contributions:

1. **Model Improvements**
   - Alternative algorithms (XGBoost, LightGBM)
   - Hyperparameter optimization
   - Feature engineering ideas

2. **API Enhancements**
   - Authentication/authorization
   - Rate limiting
   - Caching layer

3. **Testing**
   - Unit tests
   - Integration tests
   - Performance benchmarks

4. **Documentation**
   - API documentation
   - Deployment guides
   - Tutorial videos

5. **Monitoring**
   - Prometheus metrics
   - Grafana dashboards
   - Alert rules

## 🚫 What Not to Contribute

- Unrelated features
- Breaking changes without discussion
- Code without tests
- Poorly formatted code
- Duplicate features

## 📞 Getting Help

- **Questions?** Open a discussion on GitHub
- **Stuck?** Ask in issues with `help wanted` label
- **Chat:** Join our community (if available)

## 📜 Code of Conduct

### Our Pledge
We are committed to making participation in this project a harassment-free experience for everyone.

### Our Standards
- Be respectful and inclusive
- Accept constructive criticism
- Focus on what's best for the community
- Show empathy towards others

### Unacceptable Behavior
- Harassment or discrimination
- Trolling or insulting comments
- Publishing others' private information
- Unprofessional conduct

## 🏆 Recognition

Contributors will be:
- Listed in README acknowledgments
- Credited in release notes
- Eligible for contributor badge

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing! Every contribution helps make this project better.** 🎉