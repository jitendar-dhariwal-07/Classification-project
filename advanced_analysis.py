"""
╔════════════════════════════════════════════════════════════════════╗
║   ADVANCED ANALYSIS: HYPERPARAMETER TUNING & OPTIMIZATION          ║
║   Demonstrates model fine-tuning, learning curve analysis, and      ║
║   feature importance evaluation for deeper insights                 ║
╚════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: Data Processing and Visualization
# ═══════════════════════════════════════════════════════════════════
import numpy as np                                      # Numerical computations
import pandas as pd                                     # Data manipulation and analysis
import matplotlib.pyplot as plt                         # Plotting library
import seaborn as sns                                   # Statistical visualization

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: scikit-learn - Data Loading and Model Selection
# ═══════════════════════════════════════════════════════════════════
from sklearn.datasets import load_iris                  # Iris dataset loader
from sklearn.model_selection import (                  # Hyperparameter tuning
    train_test_split,                                   # Data splitting
    GridSearchCV,                                       # Exhaustive parameter search
    RandomizedSearchCV                                  # Random parameter search
)
from sklearn.preprocessing import StandardScaler        # Feature normalization

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: scikit-learn - Classifiers
# ═══════════════════════════════════════════════════════════════════
from sklearn.tree import DecisionTreeClassifier         # Decision Tree classifier
from sklearn.ensemble import RandomForestClassifier     # Random Forest classifier
from sklearn.svm import SVC                             # Support Vector Machine
from sklearn.neighbors import KNeighborsClassifier      # K-Nearest Neighbors

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════
from sklearn.metrics import (
    accuracy_score,                                     # Accuracy metric
    classification_report                               # Detailed classification metrics
)

# Suppress warning messages for cleaner output
import warnings
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════════════════
# ADVANCED ANALYSIS CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class AdvancedAnalysis:
    """
    Advanced machine learning analysis including hyperparameter tuning and
    model optimization strategies.
    
    Techniques Demonstrated:
    ────────────────────────
    1. Hyperparameter Tuning
       - GridSearchCV: Exhaustive search over parameter combinations
       - RandomizedSearchCV: Random sampling of parameter space
    
    2. Learning Curve Analysis
       - Diagnoses overfitting vs underfitting
       - Shows model performance across training set sizes
    
    3. Feature Importance Analysis
       - Identifies which features are most influential
       - Helpful for feature engineering and selection
    
    Attributes:
    ───────────
        iris: Iris dataset object
        X, y: Features and labels
        X_train, X_test: Training and testing features
        y_train, y_test: Training and testing labels
        scaler: Feature normalization tool
    """
    
    def __init__(self):
        """
        Initialize the Advanced Analysis system.
        
        - Loads the Iris dataset
        - Performs train-test split with stratification
        - Applies feature scaling (StandardScaler)
        """
        # ═══ Load Dataset ═══
        self.iris = load_iris()                         # Load Iris dataset
        self.X = self.iris.data                         # Features (150 x 4)
        self.y = self.iris.target                       # Labels (150,)
        
        # ═══ Data Splitting ═══
        # Stratified split ensures class balance in train/test sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y,
            test_size=0.2,                              # 20% for testing
            random_state=42,                            # Reproducible split
            stratify=self.y                             # Maintain class distribution
        )
        
        # ═══ Feature Scaling ═══
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
    
    def hyperparameter_tuning_random_forest(self):
        """
        Tune Random Forest hyperparameters using GridSearchCV.
        
        GridSearchCV performs exhaustive search over specified parameter values.
        For each combination, it trains a model and evaluates it using
        cross-validation to find the best parameters.
        
        Parameters tuned:
        - n_estimators: Number of trees in the forest
        - max_depth: Maximum depth of each tree
        - min_samples_split: Minimum samples needed to split a node
        - min_samples_leaf: Minimum samples at leaf node
        - max_features: Number of features to consider for splitting
        
        Returns:
        ────────
        Best trained Random Forest model with optimal parameters
        """
        print("=" * 70)
        print("🎯 HYPERPARAMETER TUNING: RANDOM FOREST (GridSearchCV)")
        print("=" * 70)
        
        # ═══ Define Parameter Grid ═══
        # Each parameter will be combined with all others
        param_grid = {
            'n_estimators': [50, 100, 200],             # Number of trees
            'max_depth': [3, 5, 7, None],               # Tree depth (None=unlimited)
            'min_samples_split': [2, 5, 10],            # Samples needed to split
            'min_samples_leaf': [1, 2, 4],              # Samples at leaf node
            'max_features': ['sqrt', 'log2']            # Feature selection strategy
        }
        
        print(f"\n🔍 Parameter Grid (combinations to test):")
        for param, values in param_grid.items():
            print(f"   • {param:<20}: {values}")
        total_combinations = np.prod([len(v) for v in param_grid.values()])
        print(f"   → Total combinations: {total_combinations}")
        
        # ═══ Create Base Model ═══
        rf = RandomForestClassifier(random_state=42)
        
        # ═══ GridSearchCV with 5-Fold Cross-Validation ═══
        print(f"\n⏳ Running GridSearchCV with 5-fold cross-validation...")
        print(f"   (This may take a minute...)")
        
        grid_search = GridSearchCV(
            rf,                                         # Model to tune
            param_grid,                                 # Parameters to search
            cv=5,                                       # 5-fold cross-validation
            n_jobs=-1,                                  # Use all processors
            verbose=0,                                  # Suppress output
            scoring='accuracy'                          # Metric to optimize
        )
        
        # Fit the grid search
        grid_search.fit(self.X_train, self.y_train)
        
        # ═══ Display Best Parameters ═══
        print(f"\n✅ GridSearchCV completed!")
        print(f"\n🏆 Best Parameters Found:")
        for param, value in grid_search.best_params_.items():
            print(f"   • {param:<20}: {value}")
        
        # ═══ Performance Results ═══
        print(f"\n📊 Best Cross-Validation Score: {grid_search.best_score_:.4f}")
        
        # Test on held-out test set
        y_pred = grid_search.predict(self.X_test)
        test_accuracy = accuracy_score(self.y_test, y_pred)
        print(f"📈 Test Set Accuracy: {test_accuracy:.4f}")
        
        # ═══ Show Top Parameter Combinations ═══
        results_df = pd.DataFrame(grid_search.cv_results_)
        top_results = results_df[[
            'param_n_estimators', 'param_max_depth',
            'param_min_samples_split', 'mean_test_score'
        ]].head(10)
        
        print(f"\n📋 Top 10 Parameter Combinations (by CV score):")
        print(top_results.to_string(index=False))
        
        return grid_search.best_estimator_
    
    def hyperparameter_tuning_svm(self):
        """
        Tune SVM hyperparameters using RandomizedSearchCV.
        
        RandomizedSearchCV is more efficient than GridSearchCV for large
        parameter spaces by randomly sampling parameter combinations instead
        of exhaustively trying all.
        
        Parameters tuned:
        - C: Regularization parameter (controls margin vs training error)
        - kernel: Type of kernel (linear, rbf, poly)
        - gamma: Kernel coefficient (affects decision boundary)
        - degree: Degree of polynomial kernel
        
        Returns:
        ────────
        Best trained SVM model with optimal parameters
        """
        print("\n" + "=" * 70)
        print("🎯 HYPERPARAMETER TUNING: SVM (RandomizedSearchCV)")
        print("=" * 70)
        
        # ═══ Define Parameter Distribution ═══
        # For RandomizedSearchCV, we define distributions rather than grids
        param_dist = {
            'C': [0.1, 1, 10, 100, 1000],              # Regularization strength
            'kernel': ['linear', 'rbf', 'poly'],       # Kernel type
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],  # Kernel coefficient
            'degree': [2, 3, 4]                        # Polynomial degree
        }
        
        print(f"\n🔍 Parameter Distribution (RandomizedSearchCV):")
        for param, values in param_dist.items():
            print(f"   • {param:<15}: {values}")
        
        # ═══ Create Base SVM Model ═══
        svm = SVC(random_state=42, probability=True)
        
        # ═══ RandomizedSearchCV with Cross-Validation ═══
        print(f"\n⏳ Running RandomizedSearchCV with 5-fold cross-validation...")
        print(f"   (Testing 30 random parameter combinations)")
        
        random_search = RandomizedSearchCV(
            svm,                                        # Model to tune
            param_dist,                                 # Parameter distribution
            n_iter=30,                                  # Number of combinations to try
            cv=5,                                       # 5-fold cross-validation
            n_jobs=-1,                                  # Use all processors
            random_state=42,                            # Reproducible randomness
            verbose=0,                                  # Suppress output
            scoring='accuracy'                          # Metric to optimize
        )
        
        # Fit the random search
        random_search.fit(self.X_train, self.y_train)
        
        # ═══ Display Best Parameters ═══
        print(f"\n✅ RandomizedSearchCV completed!")
        print(f"\n🏆 Best Parameters Found:")
        for param, value in random_search.best_params_.items():
            print(f"   • {param:<15}: {value}")
        
        # ═══ Performance Results ═══
        print(f"\n📊 Best Cross-Validation Score: {random_search.best_score_:.4f}")
        
        # Test on held-out test set
        y_pred = random_search.predict(self.X_test)
        test_accuracy = accuracy_score(self.y_test, y_pred)
        print(f"📈 Test Set Accuracy: {test_accuracy:.4f}")
        
        return random_search.best_estimator_
        
        svm = SVC(random_state=42, probability=True)
        
        print(f"\n⏳ Running RandomizedSearchCV with 5-fold cross-validation...")
        print(f"   (Testing 30 random parameter combinations)")
        random_search = RandomizedSearchCV(
            svm, param_dist, n_iter=30, cv=5, n_jobs=-1, 
            random_state=42, verbose=0, scoring='accuracy'
        )
        random_search.fit(self.X_train, self.y_train)
        
        print(f"\n✅ RandomizedSearchCV completed!")
        print(f"\n🏆 Best Parameters: {random_search.best_params_}")
        print(f"📊 Best CV Score: {random_search.best_score_:.4f}")
        
        # Test performance
        y_pred = random_search.predict(self.X_test)
        test_accuracy = accuracy_score(self.y_test, y_pred)
        print(f"📈 Test Accuracy: {test_accuracy:.4f}")
        
        return random_search.best_estimator_
    
    def hyperparameter_tuning_knn(self):
        """
        Tune K-Nearest Neighbors hyperparameters using GridSearchCV.
        
        Parameters tuned:
        - n_neighbors: Number of neighbors to consider
        - weights: How to weight neighbors (uniform vs distance-based)
        - metric: Distance metric (euclidean, manhattan, minkowski)
        
        Returns:
        ────────
        Best trained KNN model with optimal parameters
        """
        print("\n" + "=" * 70)
        print("🎯 HYPERPARAMETER TUNING: K-NEAREST NEIGHBORS")
        print("=" * 70)
        
        # ═══ Define Parameter Grid ═══
        param_grid = {
            'n_neighbors': [3, 5, 7, 9, 11, 15],       # Number of neighbors
            'weights': ['uniform', 'distance'],         # Weighting scheme
            'metric': ['euclidean', 'manhattan', 'minkowski']  # Distance metric
        }
        
        print(f"\n🔍 Parameter Grid:")
        for param, values in param_grid.items():
            print(f"   • {param:<15}: {values}")
        
        knn = KNeighborsClassifier()
        
        print(f"\n⏳ Running GridSearchCV with 5-fold cross-validation...")
        grid_search = GridSearchCV(
            knn, param_grid, cv=5, n_jobs=-1, verbose=0, scoring='accuracy'
        )
        grid_search.fit(self.X_train, self.y_train)
        
        print(f"\n✅ GridSearchCV completed!")
        print(f"\n🏆 Best Parameters Found:")
        for param, value in grid_search.best_params_.items():
            print(f"   • {param:<15}: {value}")
        print(f"📊 Best CV Score: {grid_search.best_score_:.4f}")
        
        # Test performance
        y_pred = grid_search.predict(self.X_test)
        test_accuracy = accuracy_score(self.y_test, y_pred)
        print(f"📈 Test Set Accuracy: {test_accuracy:.4f}")
        
        return grid_search.best_estimator_
    
    def learning_curve_analysis(self, model, name):
        """Analyze learning curves to detect overfitting/underfitting"""
        print("\n" + "=" * 70)
        print(f"LEARNING CURVE ANALYSIS: {name}")
        print("=" * 70)
        
        train_sizes = np.linspace(0.1, 1.0, 10)
        train_scores = []
        val_scores = []
        
        for train_size in train_sizes:
            if train_size == 1.0:
                X_t = self.X_train
                y_t = self.y_train
            else:
                indices = np.random.RandomState(42).choice(
                    len(self.X_train), 
                    size=int(train_size * len(self.X_train)), 
                    replace=False
                )
                X_t = self.X_train[indices]
                y_t = self.y_train[indices]
            
            model.fit(X_t, y_t)
            train_score = model.score(X_t, y_t)
            val_score = model.score(self.X_test, self.y_test)
            
            train_scores.append(train_score)
            val_scores.append(val_score)
        
        print(f"\n📊 Learning Curve Data:")
        lc_df = pd.DataFrame({
            'Training Size': (train_sizes * len(self.X_train)).astype(int),
            'Train Accuracy': train_scores,
            'Validation Accuracy': val_scores
        })
        print(lc_df)
        
        # Visualize
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes * 100, train_scores, 'o-', label='Training Accuracy', linewidth=2)
        plt.plot(train_sizes * 100, val_scores, 's-', label='Validation Accuracy', linewidth=2)
        plt.xlabel('Training Set Size (%)', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title(f'Learning Curve - {name}', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'learning_curve_{name.replace(" ", "_").lower()}.png', dpi=300)
        print(f"\n✅ Learning curve saved as 'learning_curve_{name.replace(' ', '_').lower()}.png'")
        plt.show()
    
    def feature_importance_analysis(self):
        """Analyze feature importance from tree-based models"""
        print("\n" + "=" * 70)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("=" * 70)
        
        # Train models
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        dt = DecisionTreeClassifier(max_depth=5, random_state=42)
        
        rf.fit(self.X_train, self.y_train)
        dt.fit(self.X_train, self.y_train)
        
        feature_names = self.iris.feature_names
        
        # Get importances
        rf_importance = rf.feature_importances_
        dt_importance = dt.feature_importances_
        
        print(f"\n📊 Feature Importance Scores:\n")
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Random Forest': rf_importance,
            'Decision Tree': dt_importance
        }).sort_values('Random Forest', ascending=False)
        
        print(importance_df.to_string(index=False))
        
        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Random Forest
        axes[0].barh(feature_names, rf_importance, color='skyblue')
        axes[0].set_xlabel('Importance Score')
        axes[0].set_title('Random Forest - Feature Importance')
        axes[0].invert_yaxis()
        for i, v in enumerate(rf_importance):
            axes[0].text(v + 0.01, i, f'{v:.3f}', va='center')
        
        # Decision Tree
        axes[1].barh(feature_names, dt_importance, color='lightcoral')
        axes[1].set_xlabel('Importance Score')
        axes[1].set_title('Decision Tree - Feature Importance')
        axes[1].invert_yaxis()
        for i, v in enumerate(dt_importance):
            axes[1].text(v + 0.01, i, f'{v:.3f}', va='center')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print(f"\n✅ Feature importance plot saved as 'feature_importance.png'")
        plt.show()
    
    def run_advanced_analysis(self):
        """
        Execute all advanced analyses in sequence.
        
        Orchestrates hyperparameter tuning, learning curve analysis,
        and feature importance analysis.
        """
        print("\n" + "🚀" * 35)
        print("ADVANCED ANALYSIS: HYPERPARAMETER TUNING & OPTIMIZATION")
        print("🚀" * 35)
        
        # ═══ Run Hyperparameter Tuning ═══
        print("\n[Phase 1] Hyperparameter Tuning")
        print("─" * 70)
        best_rf = self.hyperparameter_tuning_random_forest()
        best_svm = self.hyperparameter_tuning_svm()
        best_knn = self.hyperparameter_tuning_knn()
        
        # ═══ Learning Curve Analysis ═══
        print("\n[Phase 2] Learning Curve Analysis")
        print("─" * 70)
        self.learning_curve_analysis(best_rf, "Random Forest (Tuned)")
        self.learning_curve_analysis(best_svm, "SVM (Tuned)")
        
        # ═══ Feature Importance Analysis ═══
        print("\n[Phase 3] Feature Importance Analysis")
        print("─" * 70)
        self.feature_importance_analysis()
        
        print("\n" + "=" * 70)
        print("✅ ADVANCED ANALYSIS COMPLETED!")
        print("=" * 70)
        print("\n📊 Generated outputs:")
        print("   • learning_curve_random_forest_(tuned).png")
        print("   • learning_curve_svm_(tuned).png")
        print("   • feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Main execution point for advanced analysis.
    
    Runs hyperparameter tuning, learning curve analysis, and
    feature importance analysis on the Iris dataset.
    """
    advanced = AdvancedAnalysis()
    advanced.run_advanced_analysis()
