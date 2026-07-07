"""
╔════════════════════════════════════════════════════════════════════╗
║   EXPERIMENT UTILITIES & ADVANCED LEARNING SCENARIOS               ║
║   Tools for testing with multiple datasets and custom scenarios    ║
║   including feature engineering and model stability analysis       ║
╚════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: Data Processing and Visualization
# ═══════════════════════════════════════════════════════════════════
import numpy as np                                      # Numerical computations
import pandas as pd                                     # Data manipulation and analysis
import matplotlib.pyplot as plt                         # Plotting library

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: scikit-learn - Datasets
# ═══════════════════════════════════════════════════════════════════
from sklearn.datasets import (
    load_wine,                                          # Wine classification dataset
    load_breast_cancer,                                 # Breast cancer classification dataset
    make_classification,                                # Synthetic classification data
    load_digits,                                        # Digit recognition dataset
    load_iris                                           # Iris flower dataset
)

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: scikit-learn - Model Selection and Preprocessing
# ═══════════════════════════════════════════════════════════════════
from sklearn.model_selection import train_test_split   # Data splitting
from sklearn.preprocessing import StandardScaler        # Feature normalization

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: scikit-learn - Classifiers
# ═══════════════════════════════════════════════════════════════════
from sklearn.linear_model import LogisticRegression    # Logistic Regression classifier
from sklearn.ensemble import RandomForestClassifier     # Random Forest classifier
from sklearn.svm import SVC                             # Support Vector Machine

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════
from sklearn.metrics import (
    accuracy_score,                                     # Accuracy metric
    classification_report,                              # Detailed metrics
    roc_auc_score                                       # ROC AUC metric
)

# Suppress warning messages for cleaner output
import warnings
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET EXPERIMENTATION CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class DatasetExperimenter:
    """
    Experiment with multiple datasets to understand algorithm behavior
    across different problem characteristics.
    
    Datasets included:
    ──────────────────
    1. Iris - 150 samples, 4 features, 3 classes (balanced)
    2. Wine - 178 samples, 13 features, 3 classes (imbalanced)
    3. Breast Cancer - 569 samples, 30 features, 2 classes
    4. Digits - 1797 samples, 64 features, 10 classes
    5. Synthetic Easy - Easily separable (1 cluster per class)
    6. Synthetic Hard - Difficult (multiple clusters, noise)
    
    This helps understand how algorithms perform on different
    problem complexities.
    """
    
    @staticmethod
    def load_datasets():
        """
        Load multiple datasets for experimentation.
        
        Returns:
        ────────
        Dictionary mapping dataset names to (X, y) tuples
        """
        datasets = {
            'Iris': load_iris_custom(),
            'Wine': load_wine_custom(),
            'Breast Cancer': load_breast_cancer_custom(),
            'Digits': load_digits_custom(),
            'Synthetic Easy': make_synthetic_easy(),
            'Synthetic Hard': make_synthetic_hard()
        }
        return datasets
    
    def compare_datasets(self):
        """
        Compare dataset characteristics and model performance.
        
        For each dataset:
        - Displays: samples, features, classes, class distribution
        - Trains models: Logistic Regression, Random Forest, SVM
        - Reports accuracy for each model
        - Creates visualization comparing results
        """
        print("=" * 70)
        print("📊 DATASET COMPARISON EXPERIMENT")
        print("=" * 70)
        
        # ═══ Load All Datasets ═══
        datasets = self.load_datasets()
        results = {}
        
        # ═══ Analyze Each Dataset ═══
        for dataset_name, (X, y) in datasets.items():
            print(f"\n🔍 Analyzing {dataset_name}...")
            
            # ─── Display Dataset Characteristics ───
            n_samples, n_features = X.shape
            n_classes = len(np.unique(y))
            class_distribution = pd.Series(y).value_counts().to_dict()
            
            print(f"   • Samples: {n_samples}")
            print(f"   • Features: {n_features}")
            print(f"   • Classes: {n_classes}")
            print(f"   • Class Distribution: {class_distribution}")
            
            # ─── Train-Test Split ───
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=0.2,                          # 20% for testing
                random_state=42,
                stratify=y                              # Maintain class distribution
            )
            
            # ─── Feature Scaling ───
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # ─── Train and Evaluate Models ───
            models = {
                'Logistic Regression': LogisticRegression(
                    max_iter=1000,
                    random_state=42
                ),
                'Random Forest': RandomForestClassifier(
                    n_estimators=100,
                    random_state=42
                ),
                'SVM': SVC(
                    kernel='rbf',
                    random_state=42
                )
            }
            
            model_results = {}
            for model_name, model in models.items():
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                model_results[model_name] = accuracy
                print(f"   • {model_name:<20}: {accuracy:.4f}")
            
            results[dataset_name] = model_results
        
        # ═══ Summary Results Table ═══
        results_df = pd.DataFrame(results).T
        
        print("\n" + "=" * 70)
        print("📊 SUMMARY TABLE - Accuracy Across All Datasets:\n")
        print(results_df.round(4).to_string())
        
        # ═══ Visualization ═══
        ax = results_df.plot(
            kind='bar',
            figsize=(12, 6),
            rot=45
        )
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_title(
            'Model Performance Across Different Datasets',
            fontsize=14,
            fontweight='bold'
        )
        ax.legend(title='Algorithm', loc='best')
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig('dataset_comparison.png', dpi=300, bbox_inches='tight')
        print("\n✅ Comparison plot saved as 'dataset_comparison.png'")
        plt.show()
        plt.tight_layout()
        plt.savefig('dataset_comparison.png', dpi=300, bbox_inches='tight')
        print("\n✅ Comparison plot saved as 'dataset_comparison.png'")
        plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# LOW ACCURACY ANALYSIS CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class UnderstandingLowAccuracy:
    """
    Learn from low accuracy scores by diagnosing problems
    and experimenting with solutions.
    
    This class demonstrates why datasets with certain characteristics
    result in lower accuracy, and explores potential remedies.
    
    Key Lessons:
    ────────────
    - Data quality matters: noisy labels hurt performance
    - Feature quality > feature quantity
    - Model complexity should match problem complexity
    - Perfect accuracy is impossible with noisy data
    """
    
    @staticmethod
    def create_difficult_scenario():
        """
        Create a scenario with low accuracy to understand why.
        
        Creates a dataset with:
        - Only 2 out of 4 features are informative
        - 15% of labels randomly flipped (noise)
        - Overlapping classes
        - Small sample size
        
        Then tests solutions and analyzes why accuracy is low.
        
        Returns:
        ────────
        (X_train_scaled, X_test_scaled, y_train, y_test)
        """
        print("=" * 70)
        print("📉 LEARNING FROM LOW ACCURACY - DIFFICULT SCENARIO")
        print("=" * 70)
        
        # ═══ Create Difficult Classification Problem ═══
        X, y = make_classification(
            n_samples=150,                              # Small sample size
            n_features=4,                               # 4 total features
            n_informative=2,                            # Only 2 are informative
            n_redundant=1,                              # 1 redundant feature
            n_clusters_per_class=2,                     # Overlapping classes
            flip_y=0.15,                                # 15% label noise
            random_state=42
        )
        
        # ═══ Display Dataset Characteristics ═══
        print(f"\n📊 Difficult Dataset Created:")
        print(f"   • Samples: {X.shape[0]}")
        print(f"   • Features: {X.shape[1]} (only 2 are informative)")
        print(f"   • Label Noise: 15% (randomly flipped)")
        print(f"   • Class Distribution: {np.bincount(y)}")
        print(f"\n💡 Why is this difficult?")
        print(f"   - 50% of features are uninformative (noise)")
        print(f"   - 15% of labels are wrong (creates ceiling)")
        print(f"   - Classes overlap (non-linear boundary)")
        
        # ═══ Data Preparation ═══
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # ═══ Test Different Solutions ═══
        print(f"\n🔧 Testing Different Solutions:\n")
        
        # Solution 1: Simple Model
        print(f"   Solution 1: Simple Model (Logistic Regression)")
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(X_train_scaled, y_train)
        acc1 = accuracy_score(y_test, lr.predict(X_test_scaled))
        print(f"   • Accuracy: {acc1:.4f}\n")
        
        # Solution 2: Complex Model
        print(f"   Solution 2: Complex Model (Random Forest)")
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        rf.fit(X_train_scaled, y_train)
        acc2 = accuracy_score(y_test, rf.predict(X_test_scaled))
        print(f"   • Accuracy: {acc2:.4f}\n")
        
        # Solution 3: Tuned Complex Model
        print(f"   Solution 3: Tuned Random Forest (Conservative)")
        rf_tuned = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42
        )
        rf_tuned.fit(X_train_scaled, y_train)
        acc3 = accuracy_score(y_test, rf_tuned.predict(X_test_scaled))
        print(f"   • Accuracy: {acc3:.4f}\n")
        
        # ═══ Analysis ═══
        print(f"📌 Why is Accuracy Low?")
        print(f"   1. Only 2/4 features are informative")
        print(f"   2. 15% of labels are randomly flipped (noise ceiling)")
        print(f"   3. Classes have overlapping regions")
        print(f"   4. Small sample size (150 samples)")
        
        print(f"\n💡 Key Insights from Solutions:")
        print(f"   • Perfect accuracy impossible with noisy labels")
        print(f"   • Need more samples for reliable training")
        print(f"   • Feature engineering critical for noisy data")
        print(f"   • Model simplicity helps with noisy data")
        print(f"   • Cross-validation helps detect overfitting")
        
        return X_train_scaled, X_test_scaled, y_train, y_test


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING EXPERIMENT CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class FeatureEngineeringExperiment:
    """
    Demonstrate the impact of feature engineering on model performance.
    
    Feature engineering techniques explored:
    ────────────────────────────────────────
    1. Ratio Features: Dividing one feature by another
    2. Interaction Features: Multiplying features together
    3. Polynomial Features: Creating powers of features
    
    These derived features can capture non-linear relationships
    and improve model performance.
    """
    
    @staticmethod
    def feature_engineering_demo():
        """
        Show how features can be created and selected.
        
        Creates engineered features from original Iris features
        and compares model performance with/without them.
        """
        print("=" * 70)
        print("🔧 FEATURE ENGINEERING EXPERIMENT")
        print("=" * 70)
        
        # ═══ Load Dataset ═══
        iris = load_iris()
        X = iris.data                                   # Original features
        y = iris.target
        feature_names = list(iris.feature_names)
        
        print(f"\n📊 Original Features ({len(feature_names)}):")
        for i, name in enumerate(feature_names, 1):
            print(f"   {i}. {name}")
        
        # ═══ Create New Features ═══
        print(f"\n🔧 Creating New Features from Original Ones...")
        
        # Feature 1: Ratio feature
        petal_sepal_ratio = X[:, 2] / (X[:, 0] + 0.001)  # Petal/Sepal length
        
        # Feature 2: Interaction feature
        interaction = X[:, 0] * X[:, 1]                # Sepal length × width
        
        # Feature 3: Polynomial feature
        sepal_length_squared = X[:, 0] ** 2            # Sepal length squared
        
        # ═══ Combine Original and Engineered Features ═══
        X_engineered = np.hstack([
            X,
            petal_sepal_ratio.reshape(-1, 1),
            interaction.reshape(-1, 1),
            sepal_length_squared.reshape(-1, 1)
        ])
        
        feature_names_engineered = feature_names + [
            'petal_sepal_ratio',
            'sepal_length_x_width',
            'sepal_length_squared'
        ]
        
        print(f"   • New Features Created: 3")
        print(f"   • Total Features Now: {X_engineered.shape[1]}")
        print(f"\n📊 New Feature Names:")
        for i, name in enumerate(feature_names_engineered[4:], 5):
            print(f"   {i}. {name}")
        
        # ═══ Train-Test Split ═══
        X_train_orig, X_test_orig, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train_eng, X_test_eng, _, _ = train_test_split(
            X_engineered, y, test_size=0.2, random_state=42
        )
        
        # ═══ Feature Scaling ═══
        scaler_orig = StandardScaler()
        scaler_eng = StandardScaler()
        
        X_train_orig = scaler_orig.fit_transform(X_train_orig)
        X_test_orig = scaler_orig.transform(X_test_orig)
        
        X_train_eng = scaler_eng.fit_transform(X_train_eng)
        X_test_eng = scaler_eng.transform(X_test_eng)
        
        # ═══ Model Performance Comparison ═══
        print(f"\n🤖 Model Performance Comparison:")
        print(f"\n{'Model':<20} {'Original Acc':<15} {'Engineered Acc':<15} {'Improvement':<15}")
        print("-" * 65)
        
        for model_name, model_class in [
            ('Logistic Regression', LogisticRegression(max_iter=1000, random_state=42)),
            ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('SVM', SVC(kernel='rbf', random_state=42))
        ]:
            # Test on original features
            model_class.fit(X_train_orig, y_train)
            acc_orig = accuracy_score(y_test, model_class.predict(X_test_orig))
            
            # Test on engineered features
            model_class.fit(X_train_eng, y_train)
            acc_eng = accuracy_score(y_test, model_class.predict(X_test_eng))
            
            # Calculate improvement
            improvement = (acc_eng - acc_orig) * 100
            
            print(f"{model_name:<20} {acc_orig:<15.4f} {acc_eng:<15.4f} {improvement:+.2f}%")
        
        print(f"\n💡 Key Insights from Feature Engineering:")
        print(f"   • Can improve model accuracy when done strategically")
        print(f"   • More features ≠ better performance (risk of overfitting)")
        print(f"   • Domain knowledge helps identify useful features")
        print(f"   • Different models benefit differently from features")
        print(f"   • Use cross-validation to validate improvements")


class ModelStabilityTest:
    """
    Test model stability across different random seeds
    to understand variance in performance
    """
    

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL STABILITY TEST CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class ModelStabilityTest:
    """
    Test model stability across different random seeds
    to understand variance in performance.
    
    Why test stability?
    ───────────────────
    - Different train-test splits can produce different results
    - Stable models have low variance across runs
    - High variance suggests model is sensitive to training data
    - Important for production systems to understand reliability
    """
    
    @staticmethod
    def stability_analysis():
        """
        Analyze how performance varies with different train-test splits.
        
        Runs 20 experiments with different random seeds and
        analyzes the distribution of accuracy scores.
        """
        print("=" * 70)
        print("🔄 MODEL STABILITY ANALYSIS (20 Runs)")
        print("=" * 70)
        
        # ═══ Load Dataset ═══
        iris = load_iris()
        X, y = iris.data, iris.target
        
        # ═══ Store Results Across Runs ═══
        results = {
            'Logistic Regression': [],
            'Random Forest': [],
            'SVM': []
        }
        
        print(f"\n⏳ Running 20 experiments with different random seeds...\n")
        
        # ═══ Run Multiple Experiments ═══
        for seed in range(20):
            # Different split each time
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=0.2,
                random_state=seed,                      # Different seed each time
                stratify=y
            )
            
            # Feature scaling
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            
            # ═══ Train and Evaluate Models ═══
            for model_name, model_class in [
                ('Logistic Regression', LogisticRegression(max_iter=1000, random_state=seed)),
                ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=seed)),
                ('SVM', SVC(kernel='rbf', random_state=seed))
            ]:
                model_class.fit(X_train, y_train)
                accuracy = accuracy_score(y_test, model_class.predict(X_test))
                results[model_name].append(accuracy)
        
        # ═══ Statistical Analysis ═══
        print(f"{'Model':<25} {'Mean':<10} {'Std Dev':<10} {'Min':<10} {'Max':<10}")
        print("-" * 55)
        
        for model_name, accuracies in results.items():
            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)
            min_acc = np.min(accuracies)
            max_acc = np.max(accuracies)
            
            print(f"{model_name:<25} {mean_acc:<10.4f} {std_acc:<10.4f} {min_acc:<10.4f} {max_acc:<10.4f}")
        
        # ═══ Visualization ═══
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Box plot: Distribution of scores
        axes[0].boxplot(
            results.values(),
            labels=results.keys()
        )
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].set_title('Model Accuracy Distribution (20 Runs)', fontsize=12)
        axes[0].set_ylim([0.9, 1.01])
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Line plot: Accuracy across runs
        for model_name, accuracies in results.items():
            axes[1].plot(
                range(20),
                accuracies,
                'o-',
                label=model_name,
                linewidth=2,
                markersize=6
            )
        
        axes[1].set_xlabel('Experiment Number', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('Model Accuracy Across 20 Runs', fontsize=12)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0.9, 1.01])
        
        plt.tight_layout()
        plt.savefig('model_stability.png', dpi=300, bbox_inches='tight')
        print(f"\n✅ Stability analysis plot saved as 'model_stability.png'")
        plt.show()


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET LOADING UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def load_iris_custom():
    """
    Load Iris dataset.
    
    Returns:
    ────────
    (X, y) - Features and labels
    """
    iris = load_iris()
    return iris.data, iris.target


def load_wine_custom():
    """
    Load Wine classification dataset.
    
    Returns:
    ────────
    (X, y) - Features and labels
    """
    wine = load_wine()
    return wine.data, wine.target


def load_breast_cancer_custom():
    """
    Load Breast Cancer classification dataset.
    
    Returns:
    ────────
    (X, y) - Features and labels
    """
    cancer = load_breast_cancer()
    return cancer.data, cancer.target


def load_digits_custom():
    """
    Load Digits classification dataset.
    
    Returns:
    ────────
    (X, y) - Features and labels
    """
    digits = load_digits()
    return digits.data, digits.target


def make_synthetic_easy():
    """
    Create an easily separable classification problem.
    
    Returns:
    ────────
    (X, y) - Synthetic features and labels
    """
    return make_classification(
        n_samples=200,                                  # 200 samples
        n_features=2,                                   # 2 features (visualizable)
        n_informative=2,                                # Both are informative
        n_redundant=0,                                  # No redundant features
        n_clusters_per_class=1,                         # 1 cluster per class
        flip_y=0.0,                                     # No label noise
        random_state=42
    )


def make_synthetic_hard():
    """
    Create a difficult classification problem.
    
    Returns:
    ────────
    (X, y) - Synthetic features and labels
    """
    return make_classification(
        n_samples=200,                                  # 200 samples
        n_features=20,                                  # 20 features
        n_informative=5,                                # Only 5 informative
        n_redundant=10,                                 # 10 redundant features
        n_clusters_per_class=3,                         # 3 clusters per class (overlap)
        flip_y=0.1,                                     # 10% label noise
        random_state=42
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Main execution point for experiment utilities.
    
    Runs four different experiments:
    1. Dataset Comparison
    2. Learning from Low Accuracy
    3. Feature Engineering Impact
    4. Model Stability Analysis
    """
    print("🚀 CLASSIFICATION EXPERIMENT UTILITIES\n")
    
    # ═══ Experiment 1: Dataset Comparison ═══
    print("\n[Experiment 1] DATASET COMPARISON")
    print("=" * 70)
    experimenter = DatasetExperimenter()
    # experimenter.compare_datasets()  # Uncomment to run
    
    # ═══ Experiment 2: Learning from Low Accuracy ═══
    print("\n[Experiment 2] LEARNING FROM LOW ACCURACY")
    print("=" * 70)
    UnderstandingLowAccuracy.create_difficult_scenario()
    
    # ═══ Experiment 3: Feature Engineering ═══
    print("\n[Experiment 3] FEATURE ENGINEERING IMPACT")
    print("=" * 70)
    FeatureEngineeringExperiment.feature_engineering_demo()
    
    # ═══ Experiment 4: Model Stability ═══
    print("\n[Experiment 4] MODEL STABILITY ANALYSIS")
    print("=" * 70)
    ModelStabilityTest.stability_analysis()
    
    print("\n" + "=" * 70)
    print("✅ ALL EXPERIMENTS COMPLETED!")
    print("=" * 70)
