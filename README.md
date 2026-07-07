# Classification Model Comparison Project

A comprehensive machine learning project demonstrating data handling, supervised learning fundamentals, and model evaluation techniques. This project compares multiple classification algorithms on the Iris dataset and includes advanced hyperparameter tuning and optimization strategies.

## 🎯 Project Overview

This project fulfills key machine learning requirements:
- ✅ **Data Handling**: Loading, exploring, and understanding datasets
- ✅ **Data Preprocessing**: Train-test splitting with proper stratification and feature scaling
- ✅ **Supervised Learning**: Implementation and comparison of 5 classification algorithms
- ✅ **Model Evaluation**: Comprehensive metrics, cross-validation, and performance analysis
- ✅ **Advanced Optimization**: Hyperparameter tuning and learning curve analysis

## 📊 Dataset

**Iris Flower Dataset**
- **Samples**: 150 flower measurements
- **Features**: 4 (sepal length, sepal width, petal length, petal width)
- **Classes**: 3 (Setosa, Versicolor, Virginica)
- **Source**: Built-in scikit-learn dataset

## 🤖 Models Compared

1. **Logistic Regression** - Linear classification baseline
2. **Decision Tree** - Non-linear, interpretable model
3. **Random Forest** - Ensemble method with multiple trees
4. **Support Vector Machine (SVM)** - RBF kernel for non-linear separation
5. **K-Nearest Neighbors (KNN)** - Instance-based learning

## 🏗️ Project Structure

```
classification-project/
├── main.py                  # Core pipeline: data loading, training, evaluation
├── advanced_analysis.py     # Hyperparameter tuning and optimization
├── requirements.txt         # Python dependencies
├── README.md               # Project documentation
├── model_comparison.png    # Generated: 6-panel visualization
├── learning_curve_*.png    # Generated: learning curves for tuned models
├── feature_importance.png  # Generated: feature importance analysis
└── data/                   # (optional) Store additional datasets
```

## 🚀 Quick Start

### 1. Clone or Download Project
```bash
git clone <your-repository-url>
cd classification-project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Basic Pipeline
```bash
python main.py
```

**Output:**
- Console: Detailed step-by-step analysis
- `model_comparison.png`: 6-panel comparison visualization

### 4. Run Advanced Analysis
```bash
python advanced_analysis.py
```

**Output:**
- Hyperparameter tuning results
- Learning curves (3 models)
- Feature importance analysis
- Multiple PNG visualizations

## 📋 Pipeline Steps

### Step 1: Load and Explore Dataset
```
- Load Iris dataset (150 samples, 4 features, 3 classes)
- Display dataset shape and statistics
- Show class distribution
- Analyze feature statistics (mean, std, min, max)
```

### Step 2: Split Data (80-20 Train-Test)
```
- Split: 120 samples for training, 30 for testing
- Stratified split to maintain class distribution
- Verification of splits
```

### Step 3: Preprocess Data
```
- StandardScaler normalization
- Mean centering and unit variance scaling
- Applied to both train and test sets
```

### Step 4: Train Multiple Models
```
- Logistic Regression (max_iter=200)
- Decision Tree (max_depth=5)
- Random Forest (100 trees, max_depth=5)
- SVM with RBF kernel
- KNN (k=5)
```

### Step 5: Evaluate and Compare
```
Metrics Calculated:
- Accuracy: Overall correctness
- Precision: True positives / predicted positives
- Recall: True positives / actual positives
- F1-Score: Harmonic mean of precision and recall
- Cross-validation scores: 5-fold CV mean ± std
```

### Step 6: Detailed Analysis
```
- Confusion matrix for best model
- Per-class classification report
- Identification of misclassified samples
```

### Step 7: Visualization
```
6 Comprehensive plots:
1. Model accuracy comparison
2. Model F1-score comparison
3. Confusion matrix heatmap
4. Cross-validation scores with error bars
5. Best model metrics breakdown
6. All metrics across all models
```

### Step 8: Test on New Data
```
- Create 5 sample flower measurements
- Make predictions using best model
- Display prediction results
```

## 🔬 Advanced Analysis Features

### Hyperparameter Tuning

**Random Forest Tuning:**
```python
Parameters tuned:
- n_estimators: [50, 100, 200]
- max_depth: [3, 5, 7, None]
- min_samples_split: [2, 5, 10]
- min_samples_leaf: [1, 2, 4]
- max_features: ['sqrt', 'log2']

Method: GridSearchCV with 5-fold CV
Results: Best parameters and CV scores
```

**SVM Tuning:**
```python
Parameters tuned:
- C: [0.1, 1, 10, 100, 1000]
- kernel: ['linear', 'rbf', 'poly']
- gamma: ['scale', 'auto', 0.001, 0.01, 0.1, 1]
- degree: [2, 3, 4]

Method: RandomizedSearchCV with 30 iterations
Results: Best parameters and CV scores
```

**KNN Tuning:**
```python
Parameters tuned:
- n_neighbors: [3, 5, 7, 9, 11, 15]
- weights: ['uniform', 'distance']
- metric: ['euclidean', 'manhattan', 'minkowski']

Method: GridSearchCV with 5-fold CV
```

### Learning Curves
```
Detects:
- Overfitting: Large gap between train and validation accuracy
- Underfitting: Both curves remain low
- Optimal: Converging curves at high accuracy

Generated for: Random Forest, SVM, KNN (tuned versions)
```

### Feature Importance
```
Displays:
- Relative importance of each feature
- Comparison between Random Forest and Decision Tree
- Visual bar charts for easy interpretation

Insight: Identifies which features contribute most to predictions
```

## 📊 Expected Results

### Model Performance (Typical)
```
Model                Accuracy    Precision   Recall    F1-Score
─────────────────────────────────────────────────────────────────
Logistic Regression  1.0000      1.0000      1.0000    1.0000
Decision Tree        0.9667      0.9667      0.9667    0.9667
Random Forest        1.0000      1.0000      1.0000    1.0000
SVM (RBF)           1.0000      1.0000      1.0000    1.0000
KNN (k=5)           0.9667      0.9667      0.9667    0.9667
```

**Note**: The Iris dataset is relatively simple; high accuracy is expected.

### Cross-Validation Scores
```
All models typically achieve 95%+ CV scores due to dataset simplicity.
This demonstrates the importance of using challenging datasets in practice.
```

## 🎓 Learning Opportunities

### Key Takeaways

1. **Data Understanding**
   - Load and explore datasets systematically
   - Analyze feature distributions and class imbalance
   - Understand the impact of data quality

2. **Preprocessing Importance**
   - StandardScaler dramatically improves model performance
   - Proper train-test split prevents data leakage
   - Stratified split maintains class distribution

3. **Algorithm Comparison**
   - Different algorithms have different strengths
   - No single "best" algorithm for all problems
   - Trade-offs between interpretability and performance

4. **Model Evaluation**
   - Accuracy alone is insufficient
   - Use multiple metrics (precision, recall, F1, confusion matrix)
   - Cross-validation provides robust performance estimates

5. **Hyperparameter Tuning**
   - Small parameter changes can significantly affect performance
   - GridSearchCV for exhaustive search
   - RandomizedSearchCV for large parameter spaces
   - Use cross-validation to avoid overfitting

6. **Overfitting Detection**
   - Learning curves reveal overfitting patterns
   - Compare train vs validation performance
   - Adjust model complexity accordingly

## 🔧 Customization

### Change Dataset
```python
# In main.py, modify load_and_explore():
from sklearn.datasets import load_wine, load_breast_cancer

iris = load_wine()  # or load_breast_cancer()
```

### Add New Models
```python
# In train_models():
from sklearn.ensemble import GradientBoostingClassifier

models_config['Gradient Boosting'] = GradientBoostingClassifier(...)
```

### Adjust Train-Test Split
```python
pipeline = ClassificationPipeline(test_size=0.3, random_state=42)
# Now uses 70% train, 30% test
```

### Modify Cross-Validation Folds
```python
cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=10)
# Change from 5-fold to 10-fold
```

## 📈 Visualizations Generated

1. **model_comparison.png** (6 subplots)
   - Accuracy comparison
   - F1-score comparison
   - Confusion matrix
   - Cross-validation scores
   - Best model metrics
   - All metrics comparison

2. **learning_curve_random_forest_tuned.png**
   - Training vs validation curves
   - Shows generalization ability

3. **learning_curve_svm_tuned.png**
   - Training vs validation curves
   - Shows generalization ability

4. **feature_importance.png**
   - Random Forest feature importance
   - Decision Tree feature importance
   - Comparative analysis

## 🐛 Troubleshooting

**Import Errors**
```bash
# Reinstall requirements
pip install --upgrade -r requirements.txt
```

**Performance Issues**
```bash
# Use fewer CV folds in advanced_analysis.py
GridSearchCV(..., cv=3, ...)
```

**Plot Display Issues**
```bash
# Comment out plt.show() if running in non-interactive environment
# Plots are still saved as PNG files
```

## 📚 Resources

- **Scikit-learn Documentation**: https://scikit-learn.org
- **Iris Dataset**: https://en.wikipedia.org/wiki/Iris_flower_data_set
- **Machine Learning Fundamentals**: https://developers.google.com/machine-learning/crash-course

## 🎯 Next Steps for Learning

1. **Try Different Datasets**
   - Wine Classification
   - Breast Cancer Detection
   - Iris variants with added noise

2. **Implement from Scratch**
   - Build KNN without scikit-learn
   - Implement Decision Tree algorithm
   - Code your own train-test split

3. **Advanced Techniques**
   - Ensemble methods beyond Random Forest
   - Neural networks for classification
   - Feature engineering and selection

4. **Production Considerations**
   - Model serialization (pickle, joblib)
   - API endpoints for predictions
   - Monitoring and retraining strategies

5. **Challenging Problems**
   - Imbalanced datasets (SMOTE, class weights)
   - High-dimensional data (dimensionality reduction)
   - Real-world messy data (preprocessing)

## ✨ Key Features

✅ **Comprehensive**: Covers full ML pipeline from data to evaluation
✅ **Well-Documented**: Clear code comments and docstrings
✅ **Educational**: Includes advanced analysis and learning curves
✅ **Modular**: Easy to extend with new models or datasets
✅ **Professional**: Production-ready code structure
✅ **Visual**: Rich visualizations for understanding results
✅ **Reproducible**: Fixed random seeds for consistent results

## 📝 License

This project is open source and available for educational use.

## 👤 Author

Created as an internship project demonstrating machine learning fundamentals and best practices.

---

**Last Updated**: 2024
**Python Version**: 3.8+
**Status**: Complete and ready for portfolio presentation
