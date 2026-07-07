"""
╔════════════════════════════════════════════════════════════════════╗
║   CLASSIFICATION MODEL COMPARISON PROJECT                           ║
║   Demonstrates data handling, supervised learning, and model        ║
║   evaluation using the Iris dataset and multiple algorithms         ║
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
# IMPORTS: scikit-learn - Data Loading and Preprocessing
# ═══════════════════════════════════════════════════════════════════
from sklearn.datasets import load_iris                  # Iris dataset loader
from sklearn.model_selection import train_test_split, cross_val_score  # Data splitting
from sklearn.preprocessing import StandardScaler        # Feature normalization

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: scikit-learn - Model Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════
from sklearn.metrics import (
    classification_report,          # Detailed classification metrics
    confusion_matrix,               # Confusion matrix
    accuracy_score,                 # Accuracy metric
    precision_score,                # Precision metric
    recall_score,                   # Recall metric
    f1_score,                       # F1 score metric
    roc_auc_score,                  # ROC AUC metric
    roc_curve                       # ROC curve coordinates
)

# ═══════════════════════════════════════════════════════════════════
# IMPORTS: scikit-learn - Classification Models
# ═══════════════════════════════════════════════════════════════════
from sklearn.linear_model import LogisticRegression    # Logistic Regression classifier
from sklearn.tree import DecisionTreeClassifier         # Decision Tree classifier
from sklearn.ensemble import RandomForestClassifier     # Random Forest classifier
from sklearn.svm import SVC                             # Support Vector Machine
from sklearn.neighbors import KNeighborsClassifier      # K-Nearest Neighbors

# Suppress warning messages for cleaner output
import warnings
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════════════════
# CORE PIPELINE CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class ClassificationPipeline:
    """
    A comprehensive classification pipeline that orchestrates the complete
    machine learning workflow from data loading to model evaluation.
    
    Pipeline Steps:
    ───────────────
    1. Load and Explore Dataset
       - Load Iris flower dataset (150 samples, 4 features, 3 classes)
       - Perform exploratory data analysis (EDA)
       - Display statistics and class distribution
    
    2. Preprocess Data
       - Stratified train-test split (80% training, 20% testing)
       - Feature scaling using StandardScaler (zero mean, unit variance)
    
    3. Train Multiple Models
       - Logistic Regression (linear classifier)
       - Decision Tree (interpretable, non-linear)
       - Random Forest (ensemble of trees)
       - Support Vector Machine (non-linear boundaries)
       - K-Nearest Neighbors (instance-based learning)
    
    4. Evaluate and Compare Performance
       - Calculate accuracy, precision, recall, F1-score
       - Perform cross-validation analysis
       - Compare all models side-by-side
    
    5. Visualize Results
       - Create 6-panel comparison visualization
       - Show confusion matrices and metrics
    
    Attributes:
    ───────────
        test_size (float): Proportion of data for testing
        random_state (int): Random seed for reproducibility
        X_train, X_test: Training and testing features
        y_train, y_test: Training and testing labels
        scaler: StandardScaler for feature normalization
        models: Dictionary storing trained models
        results: Dictionary storing performance metrics
    """
    
    def __init__(self, test_size=0.2, random_state=42):
        """
        Initialize the Classification Pipeline.
        
        Parameters:
        ───────────
        test_size : float, default=0.2
            Fraction of dataset reserved for testing (e.g., 0.2 = 20%)
        random_state : int, default=42
            Random seed for reproducibility and consistent results
        """
        # ═══ Configuration Parameters ═══
        self.test_size = test_size                      # Percentage of data for testing
        self.random_state = random_state                # Seed for reproducibility
        
        # ═══ Data Storage (Features and Labels) ═══
        self.X_train = None                             # Training feature matrix
        self.X_test = None                              # Testing feature matrix
        self.y_train = None                             # Training target labels
        self.y_test = None                              # Testing target labels
        
        # ═══ Preprocessing Tools ═══
        self.scaler = StandardScaler()                  # Feature normalization (scaling)
        
        # ═══ Model and Results Storage ═══
        self.models = {}                                # Stores all trained models
        self.results = {}                               # Stores performance metrics
        
        # ═══ Dataset Metadata ═══
        self.feature_names = None                       # Names of input features
        self.target_names = None                        # Names of output classes
        
    def load_and_explore(self):
        """
        Load the Iris dataset and perform exploratory data analysis (EDA).
        
        This function:
        - Loads the Iris flower dataset
        - Displays dataset shape and basic statistics
        - Shows class distribution
        - Analyzes feature statistics (mean, std, min, max, etc.)
        
        Returns:
        ────────
        pd.DataFrame
            DataFrame containing features, target, and target names
        """
        print("=" * 70)
        print("📊 STEP 1: LOAD AND EXPLORE DATASET")
        print("=" * 70)
        
        # ═══ Load the Iris Dataset ═══
        # The Iris dataset is a classic machine learning dataset with:
        # - 150 samples of iris flowers
        # - 4 features per sample (sepal/petal measurements in cm)
        # - 3 classes (Setosa, Versicolor, Virginica)
        iris = load_iris()
        self.X = iris.data                              # Feature matrix (150 x 4)
        self.y = iris.target                            # Target labels (150,)
        self.feature_names = iris.feature_names         # Feature names list
        self.target_names = iris.target_names           # Class names list
        
        # ═══ Create DataFrame for Easier Analysis ═══
        # Converting to DataFrame allows for easier data inspection and manipulation
        df = pd.DataFrame(self.X, columns=self.feature_names)
        df['target'] = self.y
        df['target_name'] = df['target'].map(lambda x: self.target_names[x])
        
        # ═══ Display Dataset Overview ═══
        print(f"\n📊 Dataset Shape and Dimensions:")
        print(f"   • Total Samples: {self.X.shape[0]}")
        print(f"   • Features per Sample: {self.X.shape[1]}")
        print(f"   • Number of Classes: {len(np.unique(self.y))}")
        
        # ═══ Display Class Distribution ═══
        print(f"\n🏷️  Class Distribution (Sample Count):")
        class_dist = df['target_name'].value_counts()
        for class_name, count in class_dist.items():
            percentage = (count / len(df)) * 100
            print(f"   • {class_name:<15}: {count:>3} samples ({percentage:>5.1f}%)")
        
        # ═══ Display Feature Statistics ═══
        print(f"\n📈 Feature Statistics (Min, Mean, Max, Std):")
        feature_stats = df.iloc[:, :-2].describe()
        print(feature_stats.round(2))
        
        print(f"\n✅ Dataset loaded successfully!")
        return df
    
    def split_data(self):
        """
        Split the dataset into training and testing sets.
        
        Uses stratified split to maintain class distribution in both sets.
        Training: 80% of data, Testing: 20% of data
        
        This ensures:
        - Models are trained on a representative sample
        - Testing set is independent and fair for evaluation
        - Class balance is maintained in both sets
        """
        print("\n" + "=" * 70)
        print("📊 STEP 2: SPLIT DATA INTO TRAINING AND TESTING SETS")
        print("=" * 70)
        
        # ═══ Stratified Train-Test Split ═══
        # stratify=self.y ensures each class has proportional representation
        # in both training and testing sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y,                             # Features and labels to split
            test_size=self.test_size,                   # Use 20% for testing
            random_state=self.random_state,             # Reproducible split
            stratify=self.y                             # Maintain class distribution
        )
        
        # ═══ Display Split Information ═══
        training_percentage = (1 - self.test_size) * 100
        testing_percentage = self.test_size * 100
        
        print(f"\n📊 Train-Test Split Ratio ({training_percentage:.0f}% - {testing_percentage:.0f}%):")
        print(f"   • Training set: {self.X_train.shape[0]:>3} samples")
        print(f"   • Testing set:  {self.X_test.shape[0]:>3} samples")
        
        # ═══ Display Class Distribution in Training Set ═══
        print(f"\n📊 Class Distribution in Training Set:")
        unique_classes, class_counts = np.unique(self.y_train, return_counts=True)
        for class_idx, count in zip(unique_classes, class_counts):
            percentage = (count / len(self.y_train)) * 100
            class_name = self.target_names[class_idx]
            print(f"   • {class_name:<15}: {count:>3} samples ({percentage:>5.1f}%)")
        
        print(f"\n✅ Data split completed successfully!")
    
    def preprocess_data(self):
        """
        Normalize features using StandardScaler.
        
        StandardScaler performs feature scaling by:
        - Centering: Subtracting mean (zero mean)
        - Scaling: Dividing by standard deviation (unit variance)
        
        Formula: x_scaled = (x - mean) / standard_deviation
        
        Benefits:
        - Brings all features to similar scale
        - Improves model convergence and performance
        - Prevents features with larger scales from dominating
        """
        print("\n" + "=" * 70)
        print("🔧 STEP 3: PREPROCESS DATA (FEATURE SCALING)")
        print("=" * 70)
        
        # ═══ Fit Scaler on Training Data and Transform ═══
        # Important: Fit on training data ONLY to avoid data leakage
        self.X_train = self.scaler.fit_transform(self.X_train)
        
        # ═══ Transform Test Data Using Training Data Statistics ═══
        # Use same scaling parameters from training data
        self.X_test = self.scaler.transform(self.X_test)
        
        # ═══ Display Scaling Statistics ═══
        print(f"\n🔧 Applied StandardScaler Normalization:")
        print(f"   • Training data mean: {self.X_train.mean():>7.4f} (should be ~0)")
        print(f"   • Training data std:  {self.X_train.std():>7.4f} (should be ~1)")
        print(f"\n💡 Interpretation:")
        print(f"   • Mean ~0 means features are centered")
        print(f"   • Std ~1 means features have unit variance")
        
        print(f"\n✅ Data preprocessing completed!")
    
    def train_models(self):
        """
        Train multiple classification algorithms.
        
        Models trained:
        1. Logistic Regression - Linear classification baseline
        2. Decision Tree - Interpretable, non-linear model
        3. Random Forest - Ensemble method (multiple trees)
        4. SVM (RBF) - Support Vector Machine with Radial Basis kernel
        5. K-Nearest Neighbors - Instance-based learning
        
        Each model learns patterns from the training data to make predictions.
        """
        print("\n" + "=" * 70)
        print("🤖 STEP 4: TRAIN MULTIPLE CLASSIFICATION MODELS")
        print("=" * 70)
        
        # ═══ Define Models with Hyperparameters ═══
        # Each model has been configured with reasonable defaults
        models_config = {
            'Logistic Regression': LogisticRegression(
                max_iter=200,                           # Maximum iterations for convergence
                random_state=self.random_state
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=5,                            # Limit tree depth to prevent overfitting
                random_state=self.random_state
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,                       # Number of trees in forest
                max_depth=5,                            # Max depth of each tree
                random_state=self.random_state
            ),
            'SVM (RBF)': SVC(
                kernel='rbf',                           # Radial Basis Function kernel
                probability=True,                       # Enable probability estimates
                random_state=self.random_state
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5                           # Consider 5 nearest neighbors
            )
        }
        
        # ═══ Train Each Model ═══
        print(f"\n🤖 Training Models:\n")
        for model_name, model in models_config.items():
            print(f"   • Training {model_name}...", end=" ")
            model.fit(self.X_train, self.y_train)      # Fit model to training data
            self.models[model_name] = model             # Store trained model
            print("✓")
        
        print(f"\n✅ All {len(self.models)} models trained successfully!")
    
    def evaluate_models(self):
        """
        Evaluate all trained models on the test set.
        
        Metrics calculated:
        - Accuracy: Percentage of correct predictions
        - Precision: Of positive predictions, how many are correct
        - Recall: Of actual positives, how many are found
        - F1-Score: Harmonic mean of precision and recall
        - Cross-Validation: Average performance across multiple folds
        """
        print("\n" + "=" * 70)
        print("📊 STEP 5: EVALUATE AND COMPARE MODELS")
        print("=" * 70)
        
        # ═══ Evaluate Each Model ═══
        for model_name, model in self.models.items():
            # Make predictions on test set
            y_pred = model.predict(self.X_test)
            
            # ═══ Calculate Performance Metrics ═══
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted')
            recall = recall_score(self.y_test, y_pred, average='weighted')
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            
            # ═══ Cross-Validation Score ═══
            # 5-fold CV: divide training data into 5 parts, train/test 5 times
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
            
            # Store results for later visualization
            self.results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred
            }
        
        # ═══ Display Results Table ═══
        print("\n📊 MODEL PERFORMANCE COMPARISON:\n")
        results_df = pd.DataFrame({
            'Accuracy': [self.results[m]['accuracy'] for m in self.models.keys()],
            'Precision': [self.results[m]['precision'] for m in self.models.keys()],
            'Recall': [self.results[m]['recall'] for m in self.models.keys()],
            'F1-Score': [self.results[m]['f1'] for m in self.models.keys()],
            'CV Mean': [self.results[m]['cv_mean'] for m in self.models.keys()],
        }, index=self.models.keys())
        
        print(results_df.round(4).to_string())
        
        # ═══ Identify Best Model ═══
        best_model_name = max(self.results, key=lambda x: self.results[x]['accuracy'])
        best_accuracy = self.results[best_model_name]['accuracy']
        print(f"\n🏆 Best Performing Model: {best_model_name}")
        print(f"   • Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    
    def detailed_analysis(self):
        """
        Provide detailed analysis for the best performing model.
        
        Includes:
        - Classification report (per-class metrics)
        - Confusion matrix (prediction breakdown)
        
        Returns the name of the best model.
        """
        print("\n" + "=" * 70)
        print("🔍 STEP 6: DETAILED ANALYSIS OF BEST MODEL")
        print("=" * 70)
        
        # ═══ Find Best Model ═══
        best_model_name = max(self.results, key=lambda x: self.results[x]['accuracy'])
        y_pred = self.results[best_model_name]['y_pred']
        
        print(f"\n🎯 Best Performing Model: {best_model_name}")
        print(f"\n📋 Classification Report (detailed metrics per class):")
        print(classification_report(
            self.y_test, y_pred,
            target_names=self.target_names
        ))
        
        print(f"\n🔍 Confusion Matrix (rows=actual, cols=predicted):")
        cm = confusion_matrix(self.y_test, y_pred)
        print(cm)
        print(f"\nInterpretation:")
        print(f"  - Diagonal elements: Correct predictions")
        print(f"  - Off-diagonal: Misclassifications")
        
        return best_model_name
    
    def visualize_results(self, best_model_name):
        """Create comprehensive visualizations"""
        print("\n" + "=" * 70)
        print("STEP 7: VISUALIZE RESULTS")
        print("=" * 70)
        
        fig = plt.figure(figsize=(16, 12))
        
        # 1. Model Comparison - Accuracy
        ax1 = plt.subplot(2, 3, 1)
        accuracies = [self.results[m]['accuracy'] for m in self.models.keys()]
        colors = ['green' if m == best_model_name else 'skyblue' for m in self.models.keys()]
        ax1.barh(list(self.models.keys()), accuracies, color=colors)
        ax1.set_xlabel('Accuracy')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_xlim([0, 1])
        for i, v in enumerate(accuracies):
            ax1.text(v + 0.02, i, f'{v:.3f}', va='center')
        
        # 2. Model Comparison - F1 Score
        ax2 = plt.subplot(2, 3, 2)
        f1_scores = [self.results[m]['f1'] for m in self.models.keys()]
        ax2.barh(list(self.models.keys()), f1_scores, color=colors)
        ax2.set_xlabel('F1-Score')
        ax2.set_title('Model F1-Score Comparison')
        ax2.set_xlim([0, 1])
        for i, v in enumerate(f1_scores):
            ax2.text(v + 0.02, i, f'{v:.3f}', va='center')
        
        # 3. Confusion Matrix for Best Model
        ax3 = plt.subplot(2, 3, 3)
        y_pred_best = self.results[best_model_name]['y_pred']
        cm = confusion_matrix(self.y_test, y_pred_best)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3, 
                   xticklabels=self.target_names, yticklabels=self.target_names)
        ax3.set_title(f'Confusion Matrix - {best_model_name}')
        ax3.set_ylabel('True Label')
        ax3.set_xlabel('Predicted Label')
        
        # 4. Cross-Validation Scores
        ax4 = plt.subplot(2, 3, 4)
        cv_means = [self.results[m]['cv_mean'] for m in self.models.keys()]
        cv_stds = [self.results[m]['cv_std'] for m in self.models.keys()]
        x_pos = np.arange(len(self.models))
        ax4.bar(x_pos, cv_means, yerr=cv_stds, capsize=5, color=colors, alpha=0.7)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(self.models.keys(), rotation=45, ha='right')
        ax4.set_ylabel('CV Score')
        ax4.set_title('Cross-Validation Scores (mean ± std)')
        ax4.set_ylim([0, 1])
        
        # 5. Metrics Comparison for Best Model
        ax5 = plt.subplot(2, 3, 5)
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        values = [
            self.results[best_model_name]['accuracy'],
            self.results[best_model_name]['precision'],
            self.results[best_model_name]['recall'],
            self.results[best_model_name]['f1']
        ]
        ax5.bar(metrics, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
        ax5.set_ylabel('Score')
        ax5.set_title(f'{best_model_name} - Performance Metrics')
        ax5.set_ylim([0, 1])
        for i, v in enumerate(values):
            ax5.text(i, v + 0.02, f'{v:.3f}', ha='center')
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 6. All Metrics Comparison
        ax6 = plt.subplot(2, 3, 6)
        metrics_data = {
            'Accuracy': [self.results[m]['accuracy'] for m in self.models.keys()],
            'Precision': [self.results[m]['precision'] for m in self.models.keys()],
            'Recall': [self.results[m]['recall'] for m in self.models.keys()],
            'F1-Score': [self.results[m]['f1'] for m in self.models.keys()]
        }
        x = np.arange(len(self.models))
        width = 0.2
        for i, (metric, values) in enumerate(metrics_data.items()):
            ax6.bar(x + i*width, values, width, label=metric)
        ax6.set_xticks(x + width * 1.5)
        ax6.set_xticklabels(self.models.keys(), rotation=45, ha='right')
        ax6.set_ylabel('Score')
        ax6.set_title('All Metrics Comparison')
        ax6.legend()
        ax6.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print(f"\n📈 Visualizations saved as 'model_comparison.png'")
        plt.show()
    
    def test_on_new_data(self):
        """
        Test the best model on custom/new data samples.
        
        Demonstrates practical use: predicting on new iris flower measurements
        that weren't in the training set.
        
        Feature values represent: sepal length, sepal width, petal length, petal width
        """
        print("\n" + "=" * 70)
        print("🌸 STEP 8: TEST ON NEW DATA (MANUAL EXAMPLES)")
        print("=" * 70)
        
        # ═══ Get Best Model ═══
        best_model_name = max(self.results, key=lambda x: self.results[x]['accuracy'])
        best_model = self.models[best_model_name]
        
        # ═══ Create Sample Data ═══
        # New hypothetical flower measurements (not from training set)
        # Features: [sepal_length, sepal_width, petal_length, petal_width]
        new_samples = np.array([
            [5.1, 3.5, 1.4, 0.2],          # Similar characteristics to Setosa
            [6.2, 2.9, 4.3, 1.3],          # Similar characteristics to Versicolor
            [7.2, 3.0, 6.1, 2.3],          # Similar characteristics to Virginica
            [4.8, 3.1, 1.6, 0.2],          # Another Setosa-like sample
            [6.5, 3.0, 5.5, 1.8],          # Another Virginica-like sample
        ])
        
        # ═══ Normalize New Data ═══
        # IMPORTANT: Use the same scaler fitted on training data
        new_samples_scaled = self.scaler.transform(new_samples)
        
        # ═══ Make Predictions ═══
        predictions = best_model.predict(new_samples_scaled)
        
        print(f"\n🌸 Using {best_model_name} for prediction on new flower data:\n")
        print(f"{'Measurement (cm)':<45} → {'Predicted Class':<15}")
        print("-" * 65)
        
        for sample, pred_idx in zip(new_samples, predictions):
            pred_class = self.target_names[pred_idx]
            measurements = f"[{sample[0]:.1f}, {sample[1]:.1f}, {sample[2]:.1f}, {sample[3]:.1f}]"
            print(f"{measurements:<45} → {pred_class:<15}")
        
        print(f"\n✅ Prediction completed!")
    
    def run_pipeline(self):
        """
        Execute the complete classification pipeline.
        
        Orchestrates all steps in sequence:
        1. Load and explore the dataset
        2. Split data into training and testing sets
        3. Preprocess (normalize) the features
        4. Train multiple classification models
        5. Evaluate and compare model performance
        6. Analyze the best performing model
        7. Visualize results
        8. Test predictions on new data
        """
        print("\n" + "🚀" * 35)
        print("IRIS FLOWER CLASSIFICATION - COMPLETE PIPELINE")
        print("🚀" * 35)
        
        # ═══ Execute Pipeline Steps in Sequence ═══
        df = self.load_and_explore()                    # Step 1
        self.split_data()                               # Step 2
        self.preprocess_data()                          # Step 3
        self.train_models()                             # Step 4
        self.evaluate_models()                          # Step 5
        best_model = self.detailed_analysis()           # Step 6
        self.visualize_results(best_model)              # Step 7
        self.test_on_new_data()                         # Step 8
        
        print("\n" + "=" * 70)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print("\n📊 Outputs generated:")
        print("   • model_comparison.png - 6-panel visualization")
        print("   • learning_curve_*.png - Learning curves (if advanced analysis run)")
        print("   • feature_importance.png - Feature importance analysis")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Main execution point for the classification pipeline.
    
    Creates a pipeline instance and runs the complete workflow.
    """
    # Create pipeline with default parameters
    pipeline = ClassificationPipeline(
        test_size=0.2,              # 20% of data for testing
        random_state=42             # For reproducible results
    )
    
    # Execute the complete pipeline
    pipeline.run_pipeline()
