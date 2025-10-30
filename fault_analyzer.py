import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
import re
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
from scipy.stats import zscore, kstest
import scipy.signal as signal
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
import xgboost as xgb
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

def sanitize_filename(filename):
  """Remove invalid characters from filename"""
  invalid_chars = '<>:"/\\|?*'
  for char in invalid_chars:
    filename = filename.replace(char, '_')
  filename = re.sub(r'[^\w\-_.]', '_', filename)
  return filename

class DataLoader:
    def __init__(self):
        pass

    def standardize_column_name(self, col_name):
        """Standardize column names across all files - IMPROVED VERSION"""
        if pd.isna(col_name):
          return ""

        # Convert to string and clean
        col_str = str(col_name).strip()

        # Remove newlines, carriage returns, and extra spaces
        col_str = re.sub(r'\s+', ' ', col_str)
        col_str = col_str.replace('\n', ' ').replace('\r', ' ').replace('\x0d', ' ')
        col_str = col_str.replace('_x000d', '') # Remove Excel artifacts

        # Remove content in parentheses but keep key info
        col_str = re.sub(r'\([^)]*\)', '', col_str)
        col_str = re.sub(r'\[.*?\]', '', col_str) # Remove brackets

        # Standardize common patterns - more comprehensive replacements
        replacements = {
          'intake manifold pressure': 'intake_manifold_pressure',
          'relative air mass': 'relative_air_mass',
          'calc.load value': 'calculated_load',
          'acc. to sae j1979': '',
          'idle torque adaptation': 'idle_torque_adaptation',
          'desired throttle position': 'desired_throttle_position',
          'absolute': 'abs',
          'hpa': '',
          '%': 'percent',
          '°c': 'celsius',
          'ml/s': 'ml_per_s',
          'pwm': 'pwm',
          'duty cycle': 'duty_cycle',
          'engine coolant temperature': 'engine_coolant_temperature',
          'oil temperature': 'oil_temperature',
          'exhaust gas temperature': 'exhaust_gas_temperature',
          'auxiliary water pump': 'auxiliary_water_pump',
          'pre-catalyst': 'pre_catalyst',
          'linearised': 'linearized',
          'calculated': 'calculated'
        }

        for old, new in replacements.items():
          col_str = col_str.replace(old, new)

        # Convert to lowercase and replace spaces with underscores
        col_str = col_str.lower()
        col_str = re.sub(r'\s+', '_', col_str.strip())
        col_str = re.sub(r'_+', '_', col_str) # Remove multiple underscores
        col_str = col_str.strip('_')

        return col_str

    def clean_column_names(self, df):
        """Clean column names using standardized approach"""
        if df is None:
          return None
        df = df.copy()
        df.columns = [self.standardize_column_name(col) for col in df.columns]
        return df

    def load_file(self, file_path, file_type, ignore_first_two=True):
        """Load Excel file and return DataFrame, optionally ignoring first two columns"""
        try:
          if not os.path.exists(file_path):
            print(f"⚠️ File not found: {file_path}")
            return None

          df = pd.read_excel(file_path)
          print(f"✓ Loaded {file_type} file: {len(df)} rows, {len(df.columns)} columns")

          # Remove first two columns if they are 'record' and 'source file'
          if ignore_first_two and len(df.columns) >= 2:
            first_col = str(df.columns[0]).lower()
            second_col = str(df.columns[1]).lower()

            # Check if first two columns match the pattern to ignore
            if ('record' in first_col or 'source' in second_col or
                'file' in second_col):
              df = df.iloc[:, 2:] # Keep all rows, but skip first two columns
              print(f"✓ Removed first two columns (record/source file) from {file_type} data")

          # Basic data cleaning
          df = df.dropna(axis=1, how='all')
          df = df.loc[:, ~df.columns.duplicated()]

          # Clean column names with standardization
          df = self.clean_column_names(df)

          print(f"✓ Final {file_type} data shape: {df.shape}")
          print(f"✓ Sample standardized columns: {list(df.columns[:3])}")
          return df
        except Exception as e:
          print(f"⚠️ Error loading {file_type} file: {str(e)}")
          return None

class FaultAnalyzer:
    def __init__(self, analyzer):
        self.analyzer = analyzer

    def perform_anomaly_detection(self, X_normal, X_analysis):
        return self.analyzer.perform_anomaly_detection(X_normal, X_analysis)

    def build_fault_classifier(self, X_normal, X_faulty):
        return self.analyzer.build_fault_classifier(X_normal, X_faulty)

    def statistical_comparison(self, X_normal, X_analysis):
        return self.analyzer.statistical_comparison(X_normal, X_analysis)

    def detect_knocking_patterns(self, data):
        return self.analyzer.detect_knocking_patterns(data)

    def make_final_decision(self, results):
        return self.analyzer.make_final_decision(results)

class AdvancedFaultAnalyzer:
  """Advanced fault analyzer with extended forecasting capabilities for 8 specific fault types"""

  def __init__(self):
    self.normal_data = None
    self.faulty_data = None
    self.fault_guide_data = None
    self.analysis_data = None
    self.target_fault = None
    self.fault_conditions = []
    self.available_faults = []

    # ML models and scalers
    self.scaler_anomaly = StandardScaler()
    self.scaler_classifier = StandardScaler()
    self.scaler_forecast = StandardScaler()
    self.classifier = None
    self.feature_importance = None

    # Forecasting models
    self.forecast_models = {}
    self.forecast_results = {}

    # Analysis results
    self.combined_results = None
    self.target_parameters = []
    self.actual_used_columns = []

    # Forecasting configuration - IMPROVED WITH BETTER DEFAULTS
    self.forecast_config = {
      'short_term_steps': 100, # Increased from 30 to 100 (11.7 minutes)
      'medium_term_hours': 24, # 24 hours
      'long_term_days': 7, # 1 week
      'very_long_term_days': 30 # 1 month
    }
    self.data_loader = DataLoader()
    self.fault_analyzer = FaultAnalyzer(self)
    self.forecasting = Forecasting(self)

    # Create directories for plots
    os.makedirs("forecasting_plots", exist_ok=True)
    os.makedirs("model_comparison", exist_ok=True)
    os.makedirs("extended_forecasts", exist_ok=True)

  def standardize_column_name(self, col_name):
    return self.data_loader.standardize_column_name(col_name)

  def clean_column_names(self, df):
    return self.data_loader.clean_column_names(df)

  def load_file(self, file_path, file_type, ignore_first_two=True):
    return self.data_loader.load_file(file_path, file_type, ignore_first_two)

  def extract_faults_from_guide(self):
    """Extract all available faults from the fault guide"""
    print("Reading fault definitions from guide...")

    self.available_faults = []

    if len(self.fault_guide_data.columns) > 0:
      fault_column = self.fault_guide_data.iloc[:, 0]
      for fault_name in fault_column:
        if pd.notna(fault_name):
          fault_str = str(fault_name).strip()
          if (fault_str and
              len(fault_str) > 1 and
              fault_str.lower() not in ['fault', 'fault name', 'fault_type', '']):
            if fault_str not in self.available_faults:
              self.available_faults.append(fault_str)

    print(f"✓ Found {len(self.available_faults)} faults in guide")
    return self.available_faults

  def select_target_fault(self):
    """Let user select which fault to analyze"""
    if not self.available_faults:
      raise Exception("No faults found in fault guide")

    print("\n🎯 AVAILABLE FAULTS:")
    for i, fault in enumerate(self.available_faults, 1):
      print(f" {i}. {fault}")

    try:
      choice = int(input(f"\nSelect fault to analyze (1-{len(self.available_faults)}): "))
      if 1 <= choice <= len(self.available_faults):
        self.target_fault = self.available_faults[choice - 1]
        print(f"✓ Selected fault: {self.target_fault}")
        return self.target_fault
      else:
        raise ValueError("Invalid selection")
    except ValueError as e:
      raise Exception(f"Invalid input: {str(e)}")

  def extract_fault_parameters(self):
    """Extract target parameters for the selected fault from fault guide"""
    print(f"Extracting target parameters for {self.target_fault}...")

    self.target_parameters = []
    self.fault_conditions = []

    # Standardize the fault guide data column names first
    self.fault_guide_data = self.clean_column_names(self.fault_guide_data)

    # Find all rows where first column matches our target fault
    fault_rows = []
    for idx, row in self.fault_guide_data.iterrows():
      if pd.notna(row.iloc[0]) and str(row.iloc[0]).strip() == self.target_fault:
        fault_rows.append(row)

    if not fault_rows:
      print(f"⚠️ No specific parameters found for fault '{self.target_fault}' in guide")
      return []

    print(f"Found {len(fault_rows)} parameter rows for {self.target_fault}")

    # Extract parameters from the second column and standardize them
    for row in fault_rows:
      if len(row) >= 2:
        parameter = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else None
        if parameter:
          # Standardize the parameter name
          standardized_param = self.standardize_column_name(parameter)
          if standardized_param and standardized_param not in self.target_parameters:
            self.target_parameters.append(standardized_param)
            print(f" ✓ Parameter: {parameter} -> {standardized_param}")

    print(f"✓ Extracted {len(self.target_parameters)} target parameters")
    return self.target_parameters

  def find_actual_column_names(self):
    """Find actual column names in datasets that match target parameters - IMPROVED VERSION"""
    print("Finding matching column names in datasets...")

    # Standardize all dataset columns first
    self.normal_data = self.clean_column_names(self.normal_data)
    self.analysis_data = self.clean_column_names(self.analysis_data)
    if self.faulty_data is not None:
      self.faulty_data = self.clean_column_names(self.faulty_data)

    matched_columns = []

    for target_param in self.target_parameters:
      found_match = False

      # First, try exact match
      if target_param in self.analysis_data.columns:
        matched_columns.append(target_param)
        print(f" ✓ EXACT MATCH: '{target_param}'")
        found_match = True
        continue

      # If no exact match, try to find the best partial match
      best_match = None
      best_score = 0

      # Check all columns in analysis data for similarity
      for actual_col in self.analysis_data.columns:
        score = self.calculate_similarity(target_param, actual_col)
        if score > best_score and score > 0.3: # Lower threshold to catch more matches
          best_score = score
          best_match = actual_col

      if best_match:
        # Verify this column exists in normal data too
        if best_match in self.normal_data.columns:
          matched_columns.append(best_match)
          print(f" ✓ SIMILAR MATCH: '{target_param}' -> '{best_match}' (score: {best_score:.2f})")
          found_match = True
        else:
          print(f" ⚠️ Match '{best_match}' not found in normal data")
      else:
        print(f" ⚠️ No match found for: {target_param}")

    # If no matches found, try to find any columns containing key words
    if not matched_columns:
      print(" 🔍 Trying keyword-based matching...")
      for target_param in self.target_parameters:
        # Extract key words from target parameter
        key_words = set(target_param.split('_'))

        for actual_col in self.analysis_data.columns:
          actual_words = set(actual_col.split('_'))

          # Check if key words are contained in actual column
          if key_words.intersection(actual_words):
            if actual_col in self.normal_data.columns:
              matched_columns.append(actual_col)
              print(f" ✓ KEYWORD MATCH: '{target_param}' -> '{actual_col}'")
              break

    self.actual_used_columns = matched_columns
    print(f"✓ Using {len(matched_columns)} matched columns: {matched_columns}")
    return matched_columns

  def calculate_similarity(self, text1, text2):
    """Calculate similarity between two texts using multiple methods - IMPROVED"""
    if text1 == text2:
      return 1.0

    # Remove common suffixes that might differ
    text1_clean = re.sub(r'_(x000d|calc|linearized|calculated)$', '', text1)
    text2_clean = re.sub(r'_(x000d|calc|linearized|calculated)$', '', text2)

    if text1_clean == text2_clean:
      return 0.95

    # Word-based similarity
    words1 = set(text1_clean.split('_'))
    words2 = set(text2_clean.split('_'))

    if not words1 or not words2:
      return 0.0

    # Jaccard similarity
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))

    jaccard_sim = intersection / union if union > 0 else 0.0

    # Sequence similarity
    seq_sim = self.sequence_similarity(text1_clean, text2_clean)

    # Check if one contains the other
    contains_sim = 0.0
    if text1_clean in text2_clean or text2_clean in text1_clean:
      contains_sim = 0.7

    # Combined score (weighted)
    combined_score = (jaccard_sim * 0.4) + (seq_sim * 0.4) + (contains_sim * 0.2)

    return combined_score

  def sequence_similarity(self, s1, s2):
    """Calculate sequence similarity between two strings"""
    if not s1 or not s2:
      return 0.0

    # Longest common subsequence
    def lcs_length(x, y):
      m, n = len(x), len(y)
      dp = [[0] * (n + 1) for _ in range(m + 1)]

      for i in range(1, m + 1):
        for j in range(1, n + 1):
          if x[i - 1] == y[j - 1]:
            dp[i][j] = dp[i - 1][j - 1] + 1
          else:
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

      return dp[m][n]

    lcs = lcs_length(s1, s2)
    return lcs / max(len(s1), len(s2))

  def prepare_focused_data(self):
    """Prepare data using only the target parameters with improved matching - FIXED VERSION"""
    print("Preparing focused data using target parameters...")

    if not self.actual_used_columns:
      print("⚠️ No matched columns found. Using comprehensive column matching.")
      return self.prepare_comprehensive_data()

    # Filter datasets to use only the matched columns that exist
    available_columns = []
    for col in self.actual_used_columns:
      exists_in_normal = col in self.normal_data.columns
      exists_in_analysis = col in self.analysis_data.columns

      if exists_in_normal and exists_in_analysis:
        available_columns.append(col)
      else:
        print(f" ⚠️ Column '{col}' missing in normal or analysis data")

    if not available_columns:
      print("⚠️ No common columns found. Using comprehensive column matching.")
      return self.prepare_comprehensive_data()

    print(f"✓ Using {len(available_columns)} common columns: {available_columns}")

    # Prepare data with available columns
    X_normal = self.normal_data[available_columns].copy()
    X_analysis = self.analysis_data[available_columns].copy()

    # Handle faulty data - FIXED: Use available_columns instead of filtering again
    X_faulty = None
    if self.faulty_data is not None:
      # Use the same available_columns, but only include those that exist in faulty data
      faulty_available = [col for col in available_columns if col in self.faulty_data.columns]
      if faulty_available:
        X_faulty = self.faulty_data[faulty_available].copy()
        print(f"✓ Using {len(faulty_available)} columns for faulty data: {faulty_available}")
      else:
        print("⚠️ No common columns in faulty data")

    # Convert to numeric and handle missing values
    X_normal = X_normal.apply(pd.to_numeric, errors='coerce')
    X_analysis = X_analysis.apply(pd.to_numeric, errors='coerce')
    if X_faulty is not None:
      X_faulty = X_faulty.apply(pd.to_numeric, errors='coerce')

    # Drop columns that became all NaN after conversion
    X_normal = X_normal.dropna(axis=1, how='all')
    X_analysis = X_analysis.dropna(axis=1, how='all')
    if X_faulty is not None:
      X_faulty = X_faulty.dropna(axis=1, how='all')

    # Get final common columns
    final_common = list(set(X_normal.columns) & set(X_analysis.columns))
    if not final_common:
      print("⚠️ No common numeric columns after conversion. Using comprehensive approach.")
      return self.prepare_comprehensive_data()

    X_normal = X_normal[final_common]
    X_analysis = X_analysis[final_common]

    # FIXED: Handle faulty data columns properly
    if X_faulty is not None:
      # Only use columns that exist in both final_common and faulty data
      faulty_final = [col for col in final_common if col in X_faulty.columns]
      if faulty_final:
        X_faulty = X_faulty[faulty_final]
      else:
        X_faulty = None
      print("⚠️ No common columns in faulty data after numeric conversion")

    # Handle missing values with median (more robust than mean)
    X_normal = X_normal.fillna(X_normal.median())
    X_analysis = X_analysis.fillna(X_analysis.median())
    if X_faulty is not None:
      X_faulty = X_faulty.fillna(X_faulty.median())

    print(f"✓ Final data shapes - Normal: {X_normal.shape}, Analysis: {X_analysis.shape}")
    if X_faulty is not None:
      print(f"✓ Faulty data shape: {X_faulty.shape}")
    else:
      print("⚠️ No faulty data available for classification")

    return X_normal, X_faulty, X_analysis, final_common

  def prepare_comprehensive_data(self):
    """Comprehensive data preparation when target parameter matching fails"""
    print("\n🔍 COMPREHENSIVE DATA PREPARATION")
    print("=" * 50)

    # Get all available columns from each dataset
    normal_cols = set(self.normal_data.columns)
    analysis_cols = set(self.analysis_data.columns)
    faulty_cols = set(self.faulty_data.columns) if self.faulty_data is not None else set()

    print(f"DEBUG - Normal columns: {len(normal_cols)}")
    print(f"DEBUG - Analysis columns: {len(analysis_cols)}")
    print(f"DEBUG - Faulty columns: {len(faulty_cols)}")

    # Find common columns across all datasets
    common_columns = list(normal_cols & analysis_cols)
    if self.faulty_data is not None:
      common_columns = list(set(common_columns) & faulty_cols)

    print(f"DEBUG - Common columns: {len(common_columns)}")

    if not common_columns:
      # If no common columns, use columns from normal and analysis only
      common_columns = list(normal_cols & analysis_cols)
      print(f"DEBUG - Common columns (normal+analysis): {len(common_columns)}")

    if not common_columns:
      # Last resort: use first few columns from each dataset
      print("DEBUG - Using first 5 columns from each dataset")
      common_columns = list(self.normal_data.columns[:5])

    print(f"✓ Using {len(common_columns)} common columns")

    # Prepare datasets
    X_normal = self.normal_data[common_columns].copy()
    X_analysis = self.analysis_data[common_columns].copy()

    X_faulty = None
    if self.faulty_data is not None:
      faulty_common = [col for col in common_columns if col in self.faulty_data.columns]
      if faulty_common:
        X_faulty = self.faulty_data[faulty_common].copy()
        print(f"✓ Using {len(faulty_common)} columns for faulty data")
      else:
        print("⚠️ No common columns in faulty data")

    # Convert to numeric and clean
    X_normal = X_normal.apply(pd.to_numeric, errors='coerce')
    X_analysis = X_analysis.apply(pd.to_numeric, errors='coerce')
    if X_faulty is not None:
      X_faulty = X_faulty.apply(pd.to_numeric, errors='coerce')

    # Handle missing values
    X_normal = X_normal.fillna(X_normal.median())
    X_analysis = X_analysis.fillna(X_analysis.median())
    if X_faulty is not None:
      X_faulty = X_faulty.fillna(X_faulty.median() if X_faulty is not None else 0)

    print(f"✓ Final data shapes - Normal: {X_normal.shape}, Analysis: {X_analysis.shape}")
    if X_faulty is not None:
      print(f"✓ Faulty data shape: {X_faulty.shape}")

    return X_normal, X_faulty, X_analysis, common_columns

  def ensure_consistent_features(self, X_normal, X_analysis, X_faulty=None):
    """Ensure all datasets have the same features"""
    print("Ensuring consistent features across datasets...")

    # Get common columns
    common_columns = list(set(X_normal.columns) & set(X_analysis.columns))
    if X_faulty is not None:
      common_columns = list(set(common_columns) & set(X_faulty.columns))

    if not common_columns:
      print("⚠️ No common columns found across datasets")
      # Use columns from normal data as base
      common_columns = list(X_normal.columns)
      print(f"Using columns from normal data: {common_columns}")

    print(f"✓ Using {len(common_columns)} common columns: {common_columns}")

    # Apply common columns to all datasets
    X_normal_consistent = X_normal[common_columns].copy()
    X_analysis_consistent = X_analysis[common_columns].copy()

    if X_faulty is not None:
      X_faulty_consistent = X_faulty[common_columns].copy()
    else:
      X_faulty_consistent = None

    return X_normal_consistent, X_faulty_consistent, X_analysis_consistent, common_columns

  def create_model_comparison_plots(self, model_performance, target_parameter, forecasts, actual_data):
    """Create comprehensive comparison plots for forecasting models"""
    print("📊 Creating model comparison plots...")

    try:
      # Create figure with subplots
      fig = plt.figure(figsize=(20, 15))

      # 1. Model Performance Comparison (R² and MSE)
      ax1 = plt.subplot(2, 3, 1)
      models = list(model_performance.keys())
      r2_scores = [model_performance[model]['r2'] for model in models]
      mse_scores = [model_performance[model]['mse'] for model in models]

      x = np.arange(len(models))
      width = 0.35

      bars1 = ax1.bar(x - width/2, r2_scores, width, label='R² Score', color='skyblue', alpha=0.8)
      ax1.set_ylabel('R² Score', color='skyblue')
      ax1.tick_params(axis='y', labelcolor='skyblue')
      ax1.set_ylim([min(r2_scores) - 0.1, max(r2_scores) + 0.1])

      ax2 = ax1.twinx()
      bars2 = ax2.bar(x + width/2, mse_scores, width, label='MSE', color='lightcoral', alpha=0.8)
      ax2.set_ylabel('MSE', color='lightcoral')
      ax2.tick_params(axis='y', labelcolor='lightcoral')

      ax1.set_xlabel('Models')
      ax1.set_title('Model Performance Comparison\n(R² vs MSE)', fontsize=14, fontweight='bold')
      ax1.set_xticks(x)
      ax1.set_xticklabels(models, rotation=45)

      # Add value labels on bars
      for i, (r2, mse) in enumerate(zip(r2_scores, mse_scores)):
        ax1.text(i - width/2, r2 + 0.01, f'{r2:.3f}', ha='center', va='bottom', fontweight='bold', color='blue')
        ax2.text(i + width/2, mse + max(mse_scores)*0.01, f'{mse:.3f}', ha='center', va='bottom', fontweight='bold', color='red')

      # 2. Forecast vs Actual (if forecasts available)
      if forecasts is not None and actual_data is not None:
        ax3 = plt.subplot(2, 3, 2)
        ax3.plot(actual_data.index, actual_data.values, 'b-', label='Historical Data', linewidth=2, alpha=0.8)
        ax3.plot(forecasts.index, forecasts.values, 'r--', label='Forecast', linewidth=2, alpha=0.8)
        ax3.fill_between(forecasts.index, forecasts.values, alpha=0.2, color='red')
        ax3.set_xlabel('Time')
        ax3.set_ylabel('Parameter Value')
        ax3.set_title(f'Forecast vs Actual\n{target_parameter}', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Add forecast confidence intervals
        forecast_mean = forecasts.mean()
        forecast_std = forecasts.std()
        ax3.axhline(y=forecast_mean + 2*forecast_std, color='orange', linestyle=':', alpha=0.7, label='±2σ')
        ax3.axhline(y=forecast_mean - 2*forecast_std, color='orange', linestyle=':', alpha=0.7)
        ax3.axhline(y=forecast_mean, color='green', linestyle='--', alpha=0.7, label='Forecast Mean')

      # 3. Model Performance Heatmap
      ax4 = plt.subplot(2, 3, 3)
      performance_data = pd.DataFrame({
        'R²': r2_scores,
        'MSE': mse_scores,
        'RMSE': [np.sqrt(mse) for mse in mse_scores]
      }, index=models)

      # Normalize for better visualization
      normalized_data = (performance_data - performance_data.min()) / (performance_data.max() - performance_data.min())
      im = ax4.imshow(normalized_data.T, cmap='YlGnBu', aspect='auto')

      ax4.set_xticks(range(len(models)))
      ax4.set_xticklabels(models, rotation=45)
      ax4.set_yticks(range(len(performance_data.columns)))
      ax4.set_yticklabels(performance_data.columns)
      ax4.set_title('Normalized Model Performance\n(Higher is Better)', fontsize=12, fontweight='bold')

      # Add text annotations
      for i in range(len(models)):
        for j in range(len(performance_data.columns)):
          ax4.text(i, j, f'{performance_data.iloc[i, j]:.3f}',
                   ha='center', va='center', fontweight='bold', fontsize=9)

      plt.colorbar(im, ax=ax4)

      # 4. Model Ranking
      ax7 = plt.subplot(2, 3, 5)
      # Rank models by R² score
      ranked_models = sorted(zip(models, r2_scores), key=lambda x: x[1], reverse=True)
      ranked_names = [model[0] for model in ranked_models]
      ranked_scores = [model[1] for model in ranked_models]

      colors_rank = ['gold', 'silver', 'chocolate', 'lightblue']
      bars_rank = ax7.bar(ranked_names, ranked_scores, color=colors_rank[:len(ranked_models)])
      ax7.set_ylabel('R² Score')
      ax7.set_title('Model Ranking by R² Score', fontsize=12, fontweight='bold')
      ax7.set_xticklabels(ranked_names, rotation=45)
      ax7.grid(True, alpha=0.3, axis='y')

      # Add ranking numbers and scores
      for i, (bar, score) in enumerate(zip(bars_rank, ranked_scores)):
        ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'#{i+1}\n{score:.3f}', ha='center', va='bottom', fontweight='bold')

      plt.tight_layout()
      plt.suptitle(f'FORECASTING MODEL COMPARISON: {target_parameter}',
                   fontsize=16, fontweight='bold', y=1.02)

      # Save the plot
      plot_filename = f"model_comparison/{sanitize_filename(target_parameter)}_comparison.png"
      plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white')
      print(f"✓ Model comparison plot saved: {plot_filename}")

      return fig

    except Exception as e:
      print(f"⚠️ Error creating model comparison plots: {e}")
      return None

  def create_forecast_visualization(self, forecast_result, target_parameter):
    """Create detailed forecast visualization"""
    if forecast_result is None:
      return None

    try:
      fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

      actual_data = forecast_result['actual_data']
      forecasts = forecast_result['forecasts']
      model_performance = forecast_result['model_performance']
      best_model_name = forecast_result['best_model_name']

      # 1. Main forecast plot
      ax1.plot(actual_data.index, actual_data.values, 'b-', linewidth=2, label='Historical Data', alpha=0.8)
      ax1.plot(forecasts.index, forecasts.values, 'r--', linewidth=2, label='Future Forecast', alpha=0.8)

      ax1.axvline(x=actual_data.index[-1], color='gray', linestyle=':', alpha=0.7, label='Forecast Start')
      ax1.set_xlabel('Time')
      ax1.set_ylabel('Parameter Value')
      ax1.set_title(f'Future Forecast: {target_parameter}\nBest Model: {best_model_name}',
                    fontsize=14, fontweight='bold')
      ax1.legend()
      ax1.grid(True, alpha=0.3)

      # 2. Model performance comparison
      models = list(model_performance.keys())
      r2_scores = [model_performance[model]['r2'] for model in models]

      colors = ['green' if score == max(r2_scores) else 'blue' for score in r2_scores]
      bars = ax2.bar(models, r2_scores, color=colors, alpha=0.7)
      ax2.set_ylabel('R² Score')
      ax2.set_title('Model R² Performance Comparison', fontsize=12, fontweight='bold')
      ax2.set_xticklabels(models, rotation=45)
      ax2.grid(True, alpha=0.3, axis='y')

      # Add value labels
      for bar, score in zip(bars, r2_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

      # 3. Forecast trend analysis
      if len(forecasts) > 1:
        trend_days = np.arange(len(forecasts))
        trend_line = np.polyfit(trend_days, forecasts.values, 1)
        trend_values = np.polyval(trend_line, trend_days)

        ax3.plot(forecasts.index, forecasts.values, 'ro-', alpha=0.6, label='Forecast')
        ax3.plot(forecasts.index, trend_values, 'g--', linewidth=2,
                 label=f'Trend (slope: {trend_line[0]:.4f})')
        ax3.set_xlabel('Forecast Time')
        ax3.set_ylabel('Forecast Value')
        ax3.set_title('Forecast Trend Analysis', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

      # 4. Statistical summary
      ax4 = plt.subplot(2, 2, 4)
      ax4.axis('off')
      stats_text = [
        f"STATISTICAL SUMMARY",
        f"Parameter: {target_parameter}",
        f"Historical Period: {len(actual_data)} time steps",
        f"Forecast Horizon: {len(forecasts)} time steps",
        f"Best Model: {best_model_name}",
        f"R² Score: {model_performance[best_model_name]['r2']:.3f}",
        f"MSE: {model_performance[best_model_name]['mse']:.3f}",
        f"Forecast Mean: {forecasts.mean():.3f}",
        f"Forecast Std: {forecasts.std():.3f}",
        f"Trend Slope: {trend_line[0]:.4f}" if len(forecasts) > 1 else "Trend: N/A"
      ]

      ax4.text(0.1, 0.9, '\n'.join(stats_text), transform=ax4.transAxes,
               fontfamily='monospace', fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

      plt.tight_layout()
      plt.suptitle(f'ADVANCED FORECAST ANALYSIS: {target_parameter}',
                   fontsize=16, fontweight='bold', y=1.02)

      # Save the plot
      plot_filename = f"forecasting_plots/{sanitize_filename(target_parameter)}_forecast.png"
      plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white')
      print(f"✓ Forecast visualization saved: {plot_filename}")

      return fig

    except Exception as e:
      print(f"⚠️ Error creating forecast visualization: {e}")
      return None

  def perform_anomaly_detection(self, X_normal, X_analysis):
    """Perform anomaly detection using multiple methods"""
    print("Performing anomaly detection...")

    # Ensure consistent features
    X_normal_consistent, _, X_analysis_consistent, _ = self.ensure_consistent_features(X_normal, X_analysis)

    # Check if we have data to analyze
    if len(X_analysis_consistent) == 0:
      print("⚠️ No analysis data available for anomaly detection")
      return {
        'all_anomalies': [],
        'anomaly_confidence': {},
        'high_confidence_anomalies': [],
        'medium_confidence_anomalies': [],
        'total_anomalies': 0,
        'anomaly_percentage': 0,
        'method_results': {}
      }

    # Scale the data
    try:
      X_normal_scaled = self.scaler_anomaly.fit_transform(X_normal_consistent)
      X_analysis_scaled = self.scaler_anomaly.transform(X_analysis_consistent)
    except Exception as e:
      print(f"⚠️ Scaling failed: {e}")
      return {
        'all_anomalies': [],
        'anomaly_confidence': {},
        'high_confidence_anomalies': [],
        'medium_confidence_anomalies': [],
        'total_anomalies': 0,
        'anomaly_percentage': 0,
        'method_results': {}
      }

    results = {}

    # Method 1: Isolation Forest
    try:
      iso_forest = IsolationForest(contamination=0.1, random_state=42)
      iso_pred = iso_forest.fit_predict(X_analysis_scaled)
      results['isolation_forest'] = {
        'anomalies': np.where(iso_pred == -1)[0],
        'anomaly_count': np.sum(iso_pred == -1),
        'anomaly_percentage': np.mean(iso_pred == -1) * 100
      }
    except Exception as e:
      print(f"⚠️ Isolation Forest failed: {e}")
      results['isolation_forest'] = {
        'anomalies': [],
        'anomaly_count': 0,
        'anomaly_percentage': 0
      }

    # Method 2: One-Class SVM
    try:
      oc_svm = OneClassSVM(nu=0.1, kernel='rbf', gamma='scale')
      svm_pred = oc_svm.fit(X_normal_scaled).predict(X_analysis_scaled)
      results['one_class_svm'] = {
        'anomalies': np.where(svm_pred == -1)[0],
        'anomaly_count': np.sum(svm_pred == -1),
        'anomaly_percentage': np.mean(svm_pred == -1) * 100
      }
    except Exception as e:
      print(f"⚠️ One-Class SVM failed: {e}")
      results['one_class_svm'] = {
        'anomalies': [],
        'anomaly_count': 0,
        'anomaly_percentage': 0
      }

    # Method 3: Local Outlier Factor
    try:
      lof = LocalOutlierFactor(n_neighbors=min(20, len(X_analysis_scaled)), contamination=0.1)
      lof_pred = lof.fit_predict(X_analysis_scaled)
      results['local_outlier'] = {
        'anomalies': np.where(lof_pred == -1)[0],
        'anomaly_count': np.sum(lof_pred == -1),
        'anomaly_percentage': np.mean(lof_pred == -1) * 100
      }
    except Exception as e:
      print(f"⚠️ Local Outlier Factor failed: {e}")
      results['local_outlier'] = {
        'anomalies': [],
        'anomaly_count': 0,
        'anomaly_percentage': 0
      }

    # Combine results
    combined_anomalies = self.combine_anomaly_results(results, len(X_analysis_consistent))

    print(f"✓ Anomaly detection completed:")
    print(f" - Total anomalies: {combined_anomalies['total_anomalies']}")
    print(f" - Anomaly percentage: {combined_anomalies['anomaly_percentage']:.1f}%")

    return combined_anomalies

  def combine_anomaly_results(self, results, total_samples):
    """Combine results from multiple anomaly detection methods"""
    if total_samples == 0:
      return {
        'all_anomalies': [],
        'anomaly_confidence': {},
        'high_confidence_anomalies': [],
        'medium_confidence_anomalies': [],
        'total_anomalies': 0,
        'anomaly_percentage': 0,
        'method_results': results
      }

    anomaly_votes = {}

    for method, result in results.items():
      anomalies = result['anomalies']
      for idx in anomalies:
        anomaly_votes[idx] = anomaly_votes.get(idx, 0) + 1

    # Calculate confidence scores
    total_methods = len(results)
    anomaly_confidence = {idx: votes/total_methods for idx, votes in anomaly_votes.items()}

    high_confidence = [idx for idx, conf in anomaly_confidence.items() if conf >= 0.5]
    medium_confidence = [idx for idx, conf in anomaly_confidence.items() if 0.3 <= conf < 0.5]

    return {
      'all_anomalies': list(anomaly_votes.keys()),
      'anomaly_confidence': anomaly_confidence,
      'high_confidence_anomalies': high_confidence,
      'medium_confidence_anomalies': medium_confidence,
      'total_anomalies': len(anomaly_votes),
      'anomaly_percentage': (len(anomaly_votes) / total_samples) * 100,
      'method_results': results
    }

  def build_fault_classifier(self, X_normal, X_faulty):
    """Build fault classifier if faulty data is available - FIXED VERSION"""
    print(f"DEBUG - Building classifier with Normal: {X_normal.shape}, Faulty: {X_faulty.shape if X_faulty is not None else 'None'}")

    if X_faulty is None:
      print("⚠️ No faulty data available for classifier training")
      return None

    if len(X_faulty) == 0:
      print("⚠️ Faulty data is empty after processing")
      return None

    print("Building fault classifier...")

    # Ensure consistent features - FIXED: Handle partial column matching
    try:
      # Get common columns between normal and faulty data
      common_cols = list(set(X_normal.columns) & set(X_faulty.columns))

      if not common_cols:
        print("⚠️ No common columns between normal and faulty data for classifier")
        return None

      print(f"DEBUG - Common columns for classifier: {common_cols}")
      print(f"DEBUG - Classifier data - Normal: {X_normal[common_cols].shape}, Faulty: {X_faulty[common_cols].shape}")

      # Use only common columns
      X_normal_consistent = X_normal[common_cols].copy()
      X_faulty_consistent = X_faulty[common_cols].copy()

      # Create labels and combine data
      y_normal = np.zeros(len(X_normal_consistent))
      y_faulty = np.ones(len(X_faulty_consistent))

      X_combined = np.vstack([X_normal_consistent, X_faulty_consistent])
      y_combined = np.hstack([y_normal, y_faulty])

      # Scale data
      X_scaled = self.scaler_classifier.fit_transform(X_combined)

      # Train classifier
      self.classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
      )

      self.classifier.fit(X_scaled, y_combined)

      # Feature importance
      self.feature_importance = pd.DataFrame({
        'feature': common_cols,
        'importance': self.classifier.feature_importances_
      }).sort_values('importance', ascending=False)

      print("✓ Fault classifier trained successfully")
      print(f"✓ Using {len(common_cols)} features for classification")
      return self.classifier

    except Exception as e:
      print(f"⚠️ Failed to build fault classifier: {e}")
      import traceback
      traceback.print_exc()
      return None

  def statistical_comparison(self, X_normal, X_analysis):
    """Compare current data with normal data statistically"""
    comparison = {}

    # Ensure consistent features
    X_normal_consistent, _, X_analysis_consistent, common_cols = self.ensure_consistent_features(X_normal, X_analysis)

    for col in common_cols:
      normal_data = X_normal_consistent[col].dropna()
      analysis_data = X_analysis_consistent[col].dropna()

      if len(normal_data) > 5 and len(analysis_data) > 5:
        # Statistical tests
        try:
          ks_stat, ks_pvalue = kstest(normal_data, analysis_data)
        except Exception as e:
          print(f"⚠️ K-S test failed for column {col}: {e}")
          ks_pvalue = 1.0

        # Mean and variance comparison
        mean_diff = analysis_data.mean() - normal_data.mean()
        mean_diff_percent = (mean_diff / normal_data.mean()) * 100 if normal_data.mean() != 0 else 0
        var_ratio = analysis_data.var() / normal_data.var() if normal_data.var() != 0 else 1

        comparison[col] = {
          'ks_pvalue': ks_pvalue,
          'distribution_different': ks_pvalue < 0.05,
          'mean_difference': mean_diff,
          'mean_difference_percent': mean_diff_percent,
          'variance_ratio': var_ratio,
          'significant_change': abs(mean_diff_percent) > 10 or var_ratio > 2 or var_ratio < 0.5
        }

    return comparison

  def detect_knocking_patterns(self, data):
    """Detect knocking-specific patterns in the data"""
    knocking_indicators = []

    # Look for vibration-related parameters
    vib_keywords = ['vibr', 'knock', 'combust', 'pressure', 'acoustic', 'accel']

    for col in data.select_dtypes(include=[np.number]).columns:
      if any(keyword in col.lower() for keyword in vib_keywords):
        col_data = data[col].dropna().values

        if len(col_data) < 10:
          continue

        try:
          # Basic statistical indicators of knocking
          std_dev = np.std(col_data)
          max_val = np.max(col_data)
          mean_val = np.mean(col_data)

          # High variability can indicate knocking
          if std_dev > mean_val * 0.5: # High relative standard deviation
            knocking_indicators.append(f"High variability in {col} (std/mean: {std_dev/mean_val:.2f})")

          # Spike detection
          spikes = np.where(col_data > mean_val + 3 * std_dev)[0]
          if len(spikes) > len(col_data) * 0.1: # More than 10% spikes
            knocking_indicators.append(f"Frequent spikes in {col} ({len(spikes)} spikes)")

        except Exception as e:
          continue

    return knocking_indicators

  def create_time_series_data(self, data, time_column=None):
    """Convert data to time series format for forecasting - CHANGED TO 7 SECONDS"""
    if data is None or len(data) == 0:
      return None

    df = data.copy()

    # If no time column specified, create a synthetic time index with 7-second intervals
    if time_column is None or time_column not in df.columns:
      print("ℹ️ No time column found. Creating synthetic time index with 7-second intervals...")
      # Create time index with 7-second intervals
      df['synthetic_time'] = pd.date_range(
        start=datetime.now() - timedelta(seconds=7*len(df)),
        periods=len(df),
        freq='7S' # 7-second frequency
      )
      time_column = 'synthetic_time'

    # Convert to datetime and set as index
    try:
      df[time_column] = pd.to_datetime(df[time_column])
      df = df.set_index(time_column).sort_index()
      print(f"✓ Created time series data with {len(df)} time points (7-second intervals)")
      return df
    except Exception as e:
      print(f"⚠️ Error creating time series: {e}")
      return None

  def prepare_forecasting_data(self, target_parameter):
    """Prepare data for time series forecasting - IMPROVED VERSION"""
    print(f"Preparing forecasting data for parameter: {target_parameter}")

    # Use analysis data for forecasting
    if self.analysis_data is None:
      print("⚠️ No analysis data available for forecasting")
      return None, None

    # Create time series data
    ts_data = self.create_time_series_data(self.analysis_data)
    if ts_data is None:
      print("⚠️ Could not create time series data")
      return None, None

    # Check if target parameter exists
    if target_parameter not in ts_data.columns:
      print(f"⚠️ Target parameter '{target_parameter}' not found in data")
      # Try to find similar parameter with improved matching
      best_match = None
      best_score = 0

      for col in ts_data.columns:
        score = self.calculate_similarity(target_parameter, col)
        if score > best_score and score > 0.3:
          best_score = score
          best_match = col

      if best_match:
        target_parameter = best_match
        print(f"✓ Using similar parameter: {target_parameter} (score: {best_score:.2f})")
      else:
        print(f"⚠️ Cannot find parameter for forecasting")
        return None, None

    if target_parameter not in ts_data.columns:
      print(f"⚠️ Cannot find parameter for forecasting")
      return None, None

    # Extract the target time series
    target_series = ts_data[target_parameter].dropna()

    if len(target_series) < 10:
      print(f"⚠️ Insufficient data points for forecasting: {len(target_series)}")
      return None, None

    print(f"✓ Time series length: {len(target_series)}")
    print(f"✓ Time range: {target_series.index.min()} to {target_series.index.max()}")
    print(f"✓ Time step: 7 seconds")

    return target_series, target_parameter

  def create_features(self, series, n_lags=7, n_features=5):
    """Create features for machine learning forecasting - IMPROVED WITH BETTER FEATURES"""
    df = pd.DataFrame({'value': series})

    # Create lag features with dynamic number of lags
    for i in range(1, n_lags + 1):
      df[f'lag_{i}'] = df['value'].shift(i)

    # Create multiple rolling statistics with adaptive windows
    window_sizes = [5, 10, 20]
    for window in window_sizes:
      if len(series) >= window:
        df[f'rolling_mean_{window}'] = df['value'].rolling(window=window).mean()
        df[f'rolling_std_{window}'] = df['value'].rolling(window=window).std()
        df[f'rolling_min_{window}'] = df['value'].rolling(window=window).min()
        df[f'rolling_max_{window}'] = df['value'].rolling(window=window).max()

    # Create time-based features
    if hasattr(series.index, 'hour'):
      df['hour'] = series.index.hour
      df['dayofweek'] = series.index.dayofweek
      df['dayofyear'] = series.index.dayofyear

    # Create rate of change features
    df['momentum_1'] = df['value'].pct_change(periods=1)
    df['momentum_3'] = df['value'].pct_change(periods=3)
    df['acceleration'] = df['momentum_1'].diff()

    # Create volatility features
    df['volatility_5'] = df['value'].rolling(window=5).std()
    df['volatility_10'] = df['value'].rolling(window=10).std()

    # Drop NaN values
    df = df.dropna()

    # Prepare features and target
    X = df.drop('value', axis=1)
    y = df['value']

    print(f"✓ Created {X.shape[1]} features for forecasting")
    return X, y

  def train_forecasting_models(self, target_parameter, forecast_steps=None):
    """Train multiple forecasting models with enhanced visualization - IMPROVED WITH DYNAMIC STEPS"""
    print(f"\n🔮 TRAINING FORECASTING MODELS")
    print("=" * 50)

    # Use configured steps if not provided
    if forecast_steps is None:
      forecast_steps = self.forecast_config['short_term_steps']

    # Prepare data
    series, actual_param = self.prepare_forecasting_data(target_parameter)
    if series is None:
      return None

    # Dynamic feature creation based on data length
    data_length = len(series)
    n_lags = min(10, max(3, data_length // 10)) # Adaptive lag selection
    print(f"✓ Using {n_lags} lags for forecasting (data length: {data_length})")

    # Create features with dynamic lags
    X, y = self.create_features(series, n_lags=n_lags)

    if len(X) < 10:
      print("⚠️ Insufficient data for training forecasting models")
      return None

    # Split data - use more data for training with larger datasets
    test_size = min(0.3, 50/len(X)) # Cap test size at 30%, but ensure minimum test samples
    X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=test_size, shuffle=False
    )

    print(f"✓ Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    models = {
      'Linear Regression': LinearRegression(),
      'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
      'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
      'XGBoost': xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    }

    model_performance = {}
    trained_models = {}

    for name, model in models.items():
      try:
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        model_performance[name] = {
          'mse': mse,
          'r2': r2,
          'model': model
        }

        trained_models[name] = model

        print(f" ✓ {name}: R² = {r2:.3f}, MSE = {mse:.3f}")

      except Exception as e:
        print(f" ⚠️ {name} training failed: {e}")

    # Select best model based on R² score
    if model_performance:
      best_model_name = max(model_performance.keys(),
                            key=lambda x: model_performance[x]['r2'])
      best_model = model_performance[best_model_name]['model']

      print(f"✓ Best model: {best_model_name} (R² = {model_performance[best_model_name]['r2']:.3f})")

      # Generate forecasts
      forecasts = self.generate_forecasts(best_model, series, forecast_steps, n_lags)

      # Create visualizations
      self.create_model_comparison_plots(model_performance, target_parameter, forecasts, series)
      self.create_forecast_visualization({
        'best_model': best_model,
        'best_model_name': best_model_name,
        'model_performance': model_performance,
        'forecasts': forecasts,
        'actual_data': series,
        'target_parameter': actual_param
      }, target_parameter)

      return {
        'best_model': best_model,
        'best_model_name': best_model_name,
        'model_performance': model_performance,
        'forecasts': forecasts,
        'actual_data': series,
        'target_parameter': actual_param,
        'forecast_steps': forecast_steps
      }

    return None

  def generate_forecasts(self, model, series, forecast_steps, n_lags=7):
    """Generate forecasts using the trained model - IMPROVED WITH BETTER FORECASTING"""
    try:
      # Prepare latest data for forecasting
      X, y = self.create_features(series, n_lags=n_lags)

      if len(X) == 0:
        return None

      # Use the last available data point
      last_features = X.iloc[-1:].copy()

      forecasts = []
      current_features = last_features.copy()

      rolling_window = list(series.values[-(max(s for s in [5, 10, 20])):])
      for step in range(forecast_steps):
        # Make prediction
        pred = model.predict(current_features)[0]
        forecasts.append(pred)
        rolling_window.append(pred)
        if len(rolling_window) > 20:
            rolling_window.pop(0)

        # Update features for next prediction - more sophisticated updating
        if step < forecast_steps - 1:
          # Shift all lag features
          for i in range(n_lags-1, 0, -1):
            current_features[f'lag_{i+1}'] = current_features[f'lag_{i}'].values
          current_features['lag_1'] = pred

          # Update rolling statistics (approximate)
          for col in current_features.columns:
              if 'rolling_mean_5' in col:
                  current_features[col] = np.mean(rolling_window[-5:])
              elif 'rolling_mean_10' in col:
                  current_features[col] = np.mean(rolling_window[-10:])
              elif 'rolling_mean_20' in col:
                  current_features[col] = np.mean(rolling_window[-20:])
              elif 'momentum' in col:
                  # Update momentum features
                  current_features[col] = 0 # Reset for simplicity

      # Create forecast dates
      last_date = series.index[-1]

      # Ensure last_date is pandas Timestamp
      if not isinstance(last_date, pd.Timestamp):
        last_date = pd.Timestamp(last_date)

      # Create forecast index with 7-second intervals
      forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(seconds=7),
        periods=forecast_steps,
        freq='7S'
      )

      forecast_series = pd.Series(forecasts, index=forecast_dates)

      total_seconds = forecast_steps * 7
      minutes = total_seconds / 60
      hours = minutes / 60

      print(f"✓ Generated {len(forecast_series)} forecasts")
      print(f"✓ Forecast range: {forecast_series.index[0]} to {forecast_series.index[-1]}")
      print(f"✓ Total forecast duration: {total_seconds} seconds ({minutes:.1f} minutes, {hours:.2f} hours)")

      return forecast_series

    except Exception as e:
      print(f"⚠️ Forecast generation failed: {e}")
      import traceback
      traceback.print_exc()
      return None

  def detect_fault_trends(self, forecasts, actual_data, threshold_std=2.0):
    """Detect potential fault trends in forecasts - CHANGED TO USE SECONDS"""
    print("Analyzing forecast trends for fault prediction...")

    fault_warnings = []

    if forecasts is None or actual_data is None:
      return fault_warnings

    try:
      # Calculate statistics from actual data
      actual_mean = actual_data.mean()
      actual_std = actual_data.std()

      # Define normal range
      upper_limit = actual_mean + threshold_std * actual_std
      lower_limit = actual_mean - threshold_std * actual_std

      # Check forecasts against limits
      abnormal_forecasts = forecasts[(forecasts > upper_limit) | (forecasts < lower_limit)]

      if len(abnormal_forecasts) > 0:
        # Find first abnormal time point
        first_abnormal_time = abnormal_forecasts.index[0]

        # Calculate time until abnormal behavior
        current_time = pd.Timestamp(datetime.now())
        seconds_from_now = (first_abnormal_time - current_time).total_seconds()

        if seconds_from_now > 0:
          minutes_from_now = seconds_from_now / 60
          fault_warnings.append({
            'type': 'PARAMETER_DEVIATION',
            'message': f"Parameter expected to exceed normal limits in {minutes_from_now:.1f} minutes ({seconds_from_now:.0f} seconds)",
            'severity': 'HIGH' if len(abnormal_forecasts) > len(forecasts) * 0.3 else 'MEDIUM',
            'first_occurrence': first_abnormal_time.strftime('%Y-%m-%d %H:%M:%S'),
            'seconds_until_fault': seconds_from_now,
            'minutes_until_fault': minutes_from_now
          })

      # Check for trend changes
      if len(forecasts) >= 7:
        trend = np.polyfit(range(len(forecasts)), forecasts.values, 1)[0]
        if abs(trend) > actual_std * 0.1: # Significant trend
          direction = "increasing" if trend > 0 else "decreasing"
          fault_warnings.append({
            'type': 'TREND_CHANGE',
            'message': f"Strong {direction} trend detected in forecasts",
            'severity': 'MEDIUM',
            'trend_slope': trend,
            'direction': direction
          })

      return fault_warnings

    except Exception as e:
      print(f"⚠️ Trend analysis failed: {e}")
      import traceback
      traceback.print_exc() # This will show the full error details
      return fault_warnings

  def create_extended_forecast_visualization(self, forecast_results, target_parameter):
    """Create comprehensive visualization for extended forecasts"""
    if not forecast_results:
      return None

    try:
      fig, axes = plt.subplots(2, 2, figsize=(20, 15))
      axes = axes.flatten()

      # 1. Multi-timeframe overview
      ax1 = axes[0]
      colors = ['blue', 'orange', 'green', 'red']
      timeframes = ['short_term', 'medium_term', 'long_term', 'very_long_term']
      labels = ['7-Second', '1-Hour', '24-Hour', '30-Day']

      for i, timeframe in enumerate(timeframes):
        if timeframe in forecast_results:
          result = forecast_results[timeframe]
          actual_data = result['actual_data']
          forecasts = result['forecasts']

          # Plot actual data
          if i == 0: # Only label once
            ax1.plot(actual_data.index, actual_data.values, 'k-', linewidth=2, label='Historical Data', alpha=0.8)

          # Plot forecasts
          ax1.plot(forecasts.index, forecasts.values, color=colors[i], linewidth=2,
                   label=f'{labels[i]} Forecast', alpha=0.7)

          # Add confidence interval
          forecast_std = forecasts.std()
          ax1.fill_between(forecasts.index,
                           forecasts.values - forecast_std,
                           forecasts.values + forecast_std,
                           alpha=0.2, color=colors[i])

      ax1.set_xlabel('Time')
      ax1.set_ylabel('Parameter Value')
      ax1.set_title(f'Multi-Timeframe Forecast Overview: {target_parameter}',
                    fontsize=14, fontweight='bold')
      ax1.legend()
      ax1.grid(True, alpha=0.3)

      # 2. Fault probability timeline
      ax2 = axes[1]
      timeframes_data = []
      fault_probabilities = []

      for timeframe in timeframes:
        if timeframe in forecast_results:
          result = forecast_results[timeframe]
          fault_warnings = result.get('fault_warnings', [])
          if fault_warnings:
            # Calculate fault probability based on warnings
            prob = min(len(fault_warnings) * 0.2, 1.0)
            timeframes_data.append(labels[timeframes.index(timeframe)])
            fault_probabilities.append(prob)

      if fault_probabilities:
        bars = ax2.bar(timeframes_data, fault_probabilities, color='red', alpha=0.7)
        ax2.set_ylabel('Fault Probability')
        ax2.set_title('Fault Probability Across Timeframes', fontsize=12, fontweight='bold')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, prob in zip(bars, fault_probabilities):
          ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{prob:.0%}', ha='center', va='bottom', fontweight='bold')

      # 3. Forecast statistics comparison
      ax3 = axes[2]
      timeframe_stats = []
      mean_values = []
      std_values = []

      for timeframe in timeframes:
        if timeframe in forecast_results:
          result = forecast_results[timeframe]
          forecasts = result['forecasts']
          timeframe_stats.append(labels[timeframes.index(timeframe)])
          mean_values.append(forecasts.mean())
          std_values.append(forecasts.std())

      if timeframe_stats:
        x_pos = np.arange(len(timeframe_stats))
        width = 0.35

        bars1 = ax3.bar(x_pos - width/2, mean_values, width, label='Mean', alpha=0.7)
        bars2 = ax3.bar(x_pos + width/2, std_values, width, label='Std Dev', alpha=0.7)

        ax3.set_xlabel('Timeframe')
        ax3.set_ylabel('Value')
        ax3.set_title('Forecast Statistics Comparison', fontsize=12, fontweight='bold')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(timeframe_stats)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

      # 4. Maintenance timeline
      ax4 = axes[3]
      ax4.axis('off')

      maintenance_text = ["MAINTENANCE TIMELINE ANALYSIS", "="*30]

      for timeframe in timeframes:
        if timeframe in forecast_results:
          result = forecast_results[timeframe]
          fault_warnings = result.get('fault_warnings', [])

          if fault_warnings:
            maintenance_text.append(f"\n{labels[timeframes.index(timeframe)]} Forecast:")
            for warning in fault_warnings[:2]: # Show first 2 warnings
              if 'minutes_until_fault' in warning:
                maintenance_text.append(f" • Fault in {warning['minutes_until_fault']:.1f} min")
              elif 'hours_until_fault' in warning:
                maintenance_text.append(f" • Fault in {warning['hours_until_fault']:.1f} hours")
              elif 'days_until_fault' in warning:
                maintenance_text.append(f" • Fault in {warning['days_until_fault']:.1f} days")

      if len(maintenance_text) > 2:
        ax4.text(0.1, 0.9, '\n'.join(maintenance_text), transform=ax4.transAxes,
                 fontfamily='monospace', fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
      else:
        ax4.text(0.1, 0.9, "No immediate maintenance required\nbased on extended forecasts",
                 transform=ax4.transAxes, fontsize=12, ha='center', va='center',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))

      plt.tight_layout()
      plt.suptitle(f'EXTENDED FORECAST ANALYSIS: {target_parameter}',
                   fontsize=16, fontweight='bold', y=1.02)

      # Save the plot
      plot_filename = f"extended_forecasts/{sanitize_filename(target_parameter)}_extended_forecast.png"
      plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white')
      print(f"✓ Extended forecast visualization saved: {plot_filename}")

      return fig

    except Exception as e:
      print(f"⚠️ Error creating extended forecast visualization: {e}")
      return None

  def generate_extended_forecasts(self, model, series, forecast_steps, frequency='7S'):
    """Generate extended forecasts with different time frequencies"""
    try:
      # Prepare latest data for forecasting
      X, y = self.create_features(series)

      if len(X) == 0:
        return None

      # Use the last available data point
      last_features = X.iloc[-1:].copy()

      forecasts = []
      current_features = last_features.copy()

      for step in range(forecast_steps):
        # Make prediction
        pred = model.predict(current_features)[0]
        forecasts.append(pred)

        # Update features for next prediction
        if step < forecast_steps - 1:
          # Shift lags
          for i in range(6, 0, -1):
            current_features[f'lag_{i+1}'] = current_features[f'lag_{i}'].values
          current_features['lag_1'] = pred

          # Update rolling statistics (simplified)
          if 'rolling_mean_7' in current_features.columns:
            current_features['rolling_mean_7'] = pred

      # Create forecast dates based on frequency
      last_date = series.index[-1]

      forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(seconds=7) if frequency == '7S' else last_date + pd.Timedelta(hours=1),
        periods=forecast_steps,
        freq=frequency
      )

      forecast_series = pd.Series(forecasts, index=forecast_dates)

      print(f"✓ Generated {len(forecast_series)} {frequency} forecasts")
      print(f"✓ Forecast range: {forecast_series.index[0]} to {forecast_series.index[-1]}")

      return forecast_series

    except Exception as e:
      print(f"⚠️ Extended forecast generation failed: {e}")
      return None

  def detect_extended_fault_trends(self, forecasts, actual_data, timeframe):
    """Detect fault trends for extended timeframes"""
    fault_warnings = []

    if forecasts is None or actual_data is None:
      return fault_warnings

    try:
      # Calculate statistics from actual data
      actual_mean = actual_data.mean()
      actual_std = actual_data.std()

      # Define normal range (wider tolerance for longer timeframes)
      if timeframe == 'short_term':
        threshold_std = 2.0
      elif timeframe == 'medium_term':
        threshold_std = 2.5
      else: # long_term and very_long_term
        threshold_std = 3.0

      upper_limit = actual_mean + threshold_std * actual_std
      lower_limit = actual_mean - threshold_std * actual_std

      # Check forecasts against limits
      abnormal_forecasts = forecasts[(forecasts > upper_limit) | (forecasts < lower_limit)]

      if len(abnormal_forecasts) > 0:
        first_abnormal_time = abnormal_forecasts.index[0]
        current_time = pd.Timestamp(datetime.now())

        if timeframe == 'short_term':
          seconds_from_now = (first_abnormal_time - current_time).total_seconds()
          minutes_from_now = seconds_from_now / 60
          fault_warnings.append({
            'type': 'SHORT_TERM_DEVIATION',
            'message': f"Parameter deviation in {minutes_from_now:.1f} minutes",
            'severity': 'HIGH',
            'first_occurrence': first_abnormal_time.strftime('%Y-%m-%d %H:%M:%S'),
            'minutes_until_fault': minutes_from_now
          })
        elif timeframe == 'medium_term':
          hours_from_now = (first_abnormal_time - current_time).total_seconds() / 3600
          fault_warnings.append({
            'type': 'MEDIUM_TERM_DEVIATION',
            'message': f"Parameter deviation in {hours_from_now:.1f} hours",
            'severity': 'MEDIUM',
            'first_occurrence': first_abnormal_time.strftime('%Y-%m-%d %H:%M'),
            'hours_until_fault': hours_from_now
          })
        elif timeframe == 'long_term':
          days_from_now = (first_abnormal_time - current_time).total_seconds() / (3600 * 24)
          fault_warnings.append({
            'type': 'LONG_TERM_DEVIATION',
            'message': f"Parameter deviation in {days_from_now:.1f} days",
            'severity': 'LOW',
            'first_occurrence': first_abnormal_time.strftime('%Y-%m-%d'),
            'days_until_fault': days_from_now
          })

      # Check for significant trends
      if len(forecasts) >= 5:
        trend = np.polyfit(range(len(forecasts)), forecasts.values, 1)[0]
        trend_significance = abs(trend) / actual_std

        if trend_significance > 0.1: # Significant trend
          direction = "increasing" if trend > 0 else "decreasing"
          fault_warnings.append({
            'type': 'TREND_ANALYSIS',
            'message': f"Strong {direction} trend detected ({trend:.4f} per step)",
            'severity': 'MEDIUM' if trend_significance > 0.2 else 'LOW',
            'trend_slope': trend,
            'direction': direction,
            'significance': trend_significance
          })

      return fault_warnings

    except Exception as e:
      print(f"⚠️ Extended trend analysis failed: {e}")
      return fault_warnings

  def perform_extended_forecasting(self, target_parameter):
    """Perform forecasting across multiple time horizons - IMPROVED WITH BETTER CONFIGURATION"""
    print(f"\n🔮 EXTENDED FORECASTING ANALYSIS")
    print("=" * 50)

    # Prepare base data
    series, actual_param = self.prepare_forecasting_data(target_parameter)
    if series is None:
      return None

    extended_results = {}

    # 1. Short-term forecasting (7-second intervals)
    short_term_steps = self.forecast_config['short_term_steps']
    print(f"\n1. Short-term forecasting (7-second intervals, {short_term_steps} steps = {short_term_steps * 7 / 60:.1f} minutes horizon)...")
    short_term_result = self.train_forecasting_models(target_parameter, short_term_steps)
    if short_term_result:
      short_term_result['fault_warnings'] = self.detect_extended_fault_trends(
        short_term_result['forecasts'], short_term_result['actual_data'], 'short_term'
      )
      extended_results['short_term'] = short_term_result

    # 2. Medium-term forecasting (1-hour horizon)
    print(f"\n2. Medium-term forecasting ({self.forecast_config['medium_term_hours']}-hour horizon)...")
    try:
      # Resample to 1-minute intervals for hourly forecasting
      hourly_data = series.resample('1T').mean().dropna()
      required_hours = self.forecast_config['medium_term_hours']
      if len(hourly_data) >= 60: # Need at least 60 minutes of data
        # Use available data to determine how far we can forecast
        max_forecast_hours = min(required_hours, len(hourly_data) // 2)
        if max_forecast_hours > 0:
          hourly_series, _ = self.prepare_forecasting_data(target_parameter)
          if hourly_series is not None:
            # Create features for hourly data
            X_hourly, y_hourly = self.create_features(hourly_series, n_lags=min(24, len(hourly_series)-1))

            if len(X_hourly) >= 10:
              # Train model on hourly data
              model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
              model.fit(X_hourly, y_hourly)

              # Generate forecast
              hourly_forecasts = self.generate_extended_forecasts(
                model, hourly_series, forecast_steps=max_forecast_hours, frequency='1H'
              )

              if hourly_forecasts is not None:
                medium_term_result = {
                  'best_model': model,
                  'best_model_name': 'RandomForest_Hourly',
                  'forecasts': hourly_forecasts,
                  'actual_data': hourly_series,
                  'target_parameter': actual_param
                }
                medium_term_result['fault_warnings'] = self.detect_extended_fault_trends(
                  hourly_forecasts, hourly_series, 'medium_term'
                )
                extended_results['medium_term'] = medium_term_result
                print(f"✓ Generated {max_forecast_hours}-hour medium-term forecast")
      else:
        print("⚠️ Insufficient data for medium-term forecasting")
    except Exception as e:
      print(f"⚠️ Medium-term forecasting failed: {e}")

    # 3. Long-term forecasting (weekly horizon)
    print(f"\n3. Long-term forecasting ({self.forecast_config['long_term_days']}-day horizon)...")
    try:
      # Use daily resampling
      daily_data = series.resample('1H').mean().dropna() # Using hourly for daily forecasts
      required_days = self.forecast_config['long_term_days']
      if len(daily_data) >= 24: # Need at least 24 hours of data
        max_forecast_days = min(required_days, len(daily_data) // 24)
        if max_forecast_days > 0:
          daily_series, _ = self.prepare_forecasting_data(target_parameter)
          if daily_series is not None:
            # Simple trend-based forecasting
            trend_model = LinearRegression()
            X_daily = np.arange(len(daily_series)).reshape(-1, 1)
            y_daily = daily_series.values

            trend_model.fit(X_daily, y_daily)

            # Forecast
            future_X = np.arange(len(daily_series), len(daily_series) + max_forecast_days).reshape(-1, 1)
            future_values = trend_model.predict(future_X)

            # Create forecast index
            last_date = daily_series.index[-1]
            forecast_dates = pd.date_range(start=last_date + pd.Timedelta(hours=1), periods=max_forecast_days, freq='1H')
            daily_forecasts = pd.Series(future_values, index=forecast_dates)

            long_term_result = {
              'best_model': trend_model,
              'best_model_name': 'LinearTrend_Daily',
              'forecasts': daily_forecasts,
              'actual_data': daily_series,
              'target_parameter': actual_param
            }
            long_term_result['fault_warnings'] = self.detect_extended_fault_trends(
              daily_forecasts, daily_series, 'long_term'
            )
            extended_results['long_term'] = long_term_result
            print(f"✓ Generated {max_forecast_days}-day long-term forecast")
      else:
        print("⚠️ Insufficient data for long-term forecasting")
    except Exception as e:
      print(f"⚠️ Long-term forecasting failed: {e}")

    # 4. Very long-term forecasting (monthly horizon)
    print(f"\n4. Very long-term forecasting ({self.forecast_config['very_long_term_days']}-day horizon)...")
    try:
      # Use daily aggregation
      weekly_data = series.resample('1D').mean().dropna()
      required_days = self.forecast_config['very_long_term_days']
      if len(weekly_data) >= 7: # Need at least 7 days of data
        max_forecast_days = min(required_days, len(weekly_data))
        if max_forecast_days > 0:
          weekly_series, _ = self.prepare_forecasting_data(target_parameter)
          if weekly_series is not None:
            # Seasonal trend model
            seasonal_model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
            X_weekly = np.column_stack([
              np.arange(len(weekly_series)),
              weekly_series.index.dayofweek,
              weekly_series.index.day
            ])
            y_weekly = weekly_series.values

            seasonal_model.fit(X_weekly, y_weekly)

            # Forecast
            last_date = weekly_series.index[-1]
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=max_forecast_days, freq='1D')
            future_X = np.column_stack([
              np.arange(len(weekly_series), len(weekly_series) + max_forecast_days),
              [d.dayofweek for d in future_dates],
              [d.day for d in future_dates]
            ])
            future_values = seasonal_model.predict(future_X[-max_forecast_days:])

            monthly_forecasts = pd.Series(future_values, index=future_dates)

            very_long_term_result = {
              'best_model': seasonal_model,
              'best_model_name': 'SeasonalTrend_Monthly',
              'forecasts': monthly_forecasts,
              'actual_data': weekly_series,
              'target_parameter': actual_param
            }
            very_long_term_result['fault_warnings'] = self.detect_extended_fault_trends(
              monthly_forecasts, weekly_series, 'very_long_term'
            )
            extended_results['very_long_term'] = very_long_term_result
            print(f"✓ Generated {max_forecast_days}-day very long-term forecast")
      else:
        print("⚠️ Insufficient data for very long-term forecasting")
    except Exception as e:
      print(f"⚠️ Very long-term forecasting failed: {e}")

    # Create comprehensive visualization
    if extended_results:
      self.create_extended_forecast_visualization(extended_results, target_parameter)
      self.generate_extended_forecast_report(extended_results, target_parameter)
    else:
      print("⚠️ No extended forecasting results generated")

    return extended_results

  def generate_extended_forecast_report(self, extended_results, target_parameter):
    """Generate detailed report for extended forecasting"""
    print(f"\n📊 EXTENDED FORECAST REPORT: {target_parameter}")
    print("=" * 60)

    critical_warnings = []
    maintenance_timeline = []

    for timeframe, results in extended_results.items():
      fault_warnings = results.get('fault_warnings', [])

      if fault_warnings:
        print(f"\n{timeframe.upper().replace('_', ' ')} FORECAST:")
        for warning in fault_warnings:
          print(f" ⚠️ {warning['message']} - Severity: {warning['severity']}")

        # Collect critical warnings
        if warning['severity'] in ['HIGH', 'MEDIUM']:
          critical_warnings.append({
            'timeframe': timeframe,
            'warning': warning
          })

        # Build maintenance timeline
        if 'minutes_until_fault' in warning:
          maintenance_timeline.append({
            'time': warning['minutes_until_fault'],
            'unit': 'minutes',
            'message': warning['message'],
            'severity': warning['severity']
          })
        elif 'hours_until_fault' in warning:
          maintenance_timeline.append({
            'time': warning['hours_until_fault'],
            'unit': 'hours',
            'message': warning['message'],
            'severity': warning['severity']
          })
        elif 'days_until_fault' in warning:
          maintenance_timeline.append({
            'time': warning['days_until_fault'],
            'unit': 'days',
            'message': warning['message'],
            'severity': warning['severity']
          })

    # Sort maintenance timeline by time
    maintenance_timeline.sort(key=lambda x: x['time'])

    # Print maintenance recommendations
    if maintenance_timeline:
      print(f"\n🛠️ MAINTENANCE TIMELINE:")
      for item in maintenance_timeline[:5]: # Show next 5 maintenance items
        print(f" • {item['time']:.1f} {item['unit']}: {item['message']}")
    else:
      print(f"\n✅ No immediate maintenance required based on extended forecasts")

    return {
      'critical_warnings': critical_warnings,
      'maintenance_timeline': maintenance_timeline,
      'extended_results': extended_results
    }

  def predict_fault_timing(self, target_parameters=None, forecast_steps=None):
    """Predict when faults might occur based on parameter forecasts - IMPROVED WITH BETTER CONFIG"""
    print(f"\n🎯 FAULT TIMING PREDICTION")
    print("=" * 50)

    if target_parameters is None:
      target_parameters = self.target_parameters

    if not target_parameters:
      print("⚠️ No target parameters specified for forecasting")
      return None

    # Use configured steps if not provided
    if forecast_steps is None:
      forecast_steps = self.forecast_config['short_term_steps']

    all_predictions = {}
    fault_predictions = []
    extended_forecasts = {}

    for param in target_parameters[:3]: # Limit to top 3 parameters
      print(f"\nForecasting parameter: {param}")

      # Standard short-term forecasting
      forecast_result = self.train_forecasting_models(param, forecast_steps)

      if forecast_result:
        all_predictions[param] = forecast_result

        try:
          # Analyze for fault trends
          fault_warnings = self.detect_fault_trends(
            forecast_result['forecasts'],
            forecast_result['actual_data']
          )

          for warning in fault_warnings:
            fault_predictions.append({
              'parameter': param,
              **warning
            })
        except Exception as e:
          print(f"⚠️ Fault trend analysis failed for {param}: {e}")

      # Extended forecasting for critical parameters
      print(f"\nPerforming extended forecasting for {param}...")
      extended_result = self.perform_extended_forecasting(param)
      if extended_result:
        extended_forecasts[param] = extended_result

    # Aggregate predictions
    total_seconds = forecast_steps * 7
    minutes = total_seconds / 60
    hours = minutes / 60

    summary_data = {
      'earliest_predicted_fault': None,
      'all_predictions': fault_predictions,
      'forecast_details': all_predictions,
      'extended_forecasts': extended_forecasts,
      'forecast_horizon_seconds': total_seconds,
      'forecast_horizon_minutes': minutes,
      'forecast_horizon_hours': hours,
      'short_term_steps': forecast_steps
    }

    # Find the earliest predicted fault across all timeframes
    earliest_faults = []
    for param, extended_data in extended_forecasts.items():
      for timeframe, results in extended_data.items():
        fault_warnings = results.get('fault_warnings', [])
        for warning in fault_warnings:
          if 'minutes_until_fault' in warning:
            earliest_faults.append({
              'parameter': param,
              'timeframe': timeframe,
              'minutes_until_fault': warning['minutes_until_fault'],
              'warning': warning
            })
          elif 'hours_until_fault' in warning:
            earliest_faults.append({
              'parameter': param,
              'timeframe': timeframe,
              'minutes_until_fault': warning['hours_until_fault'] * 60,
              'warning': warning
            })
          elif 'days_until_fault' in warning:
            earliest_faults.append({
              'parameter': param,
              'timeframe': timeframe,
              'minutes_until_fault': warning['days_until_fault'] * 24 * 60,
              'warning': warning
            })

    if earliest_faults:
      earliest_fault = min(earliest_faults, key=lambda x: x['minutes_until_fault'])
      summary_data['earliest_predicted_fault'] = earliest_fault

      # Convert to appropriate time unit for display
      minutes = earliest_fault['minutes_until_fault']
      if minutes < 60:
        time_display = f"{minutes:.1f} minutes"
      elif minutes < 1440:
        time_display = f"{minutes/60:.1f} hours"
      else:
        time_display = f"{minutes/1440:.1f} days"

      print(f"✓ Earliest fault prediction: {time_display}")
      print(f"✓ Parameter: {earliest_fault['parameter']}")
      print(f"✓ Timeframe: {earliest_fault['timeframe']}")
      print(f"✓ Short-term forecast: {forecast_steps} steps ({minutes:.1f} minutes total horizon)")
    else:
      print(f"ℹ️ No clear fault timing predictions within {forecast_steps}-step forecast horizon")
      print(f"ℹ️ Forecast covers {minutes:.1f} minutes ({hours:.2f} hours) into the future")

    return summary_data

  def generate_recommendation(self, fault_detected, priority, fault_type=None):
    """Generate maintenance recommendations for all 8 specific fault types"""
    if fault_type is None:
      fault_type = self.target_fault

    # Convert fault type to standardized name for matching
    fault_lower = str(fault_type).lower()

    if not fault_detected:
      return {
        'action': 'CONTINUE NORMAL OPERATION',
        'steps': [
          'Maintain regular maintenance schedule',
          'Continue routine monitoring',
          'Document current operating state',
          'Review historical data for trends'
        ],
        'maintenance_schedule': 'Follow standard maintenance intervals',
        'monitoring_frequency': 'Continue regular monitoring',
        'estimated_repair_time': 'N/A',
        'critical_components': []
      }

    # Define recommendations for each specific fault type from the guide
    fault_recommendations = {
      'battery/electrical issues': {
        'HIGH': {
          'action': 'IMMEDIATE ACTION REQUIRED - Critical electrical system failure',
          'steps': [
            'Check battery voltage and state of charge immediately',
            'Test alternator output and charging system',
            'Inspect all major electrical connections and grounds',
            'Check starter motor and electrical wiring',
            'Verify proper operation of fuses and relays',
            'Test battery load capacity and cold cranking amps',
            'Inspect battery terminals for corrosion'
          ],
          'maintenance_schedule': 'Immediate electrical system repair',
          'monitoring_frequency': 'Continuous voltage monitoring',
          'estimated_repair_time': '2-4 hours',
          'critical_components': ['Battery', 'Alternator', 'Starter', 'Voltage Regulator']
        },
        'MEDIUM': {
          'action': 'SCHEDULE ELECTRICAL SYSTEM INSPECTION - Early electrical issues detected',
          'steps': [
            'Schedule electrical system diagnosis within 3 days',
            'Load test battery and check charging system',
            'Inspect wiring harness for damage or wear',
            'Check all electrical connections and grounds',
            'Monitor battery voltage during operation',
            'Test parasitic draw if applicable'
          ],
          'maintenance_schedule': 'Inspection within 3 days',
          'monitoring_frequency': 'Daily voltage checks',
          'estimated_repair_time': '1-2 hours',
          'critical_components': ['Battery', 'Alternator', 'Wiring Harness']
        }
      },
      'cooling system failure': {
        'HIGH': {
          'action': 'EMERGENCY SHUTDOWN - Critical cooling system failure detected',
          'steps': [
            'Shutdown engine immediately to prevent overheating damage',
            'Check coolant level and condition (when cool)',
            'Inspect radiator, hoses, and coolant passages for leaks',
            'Test radiator cap pressure and thermostat operation',
            'Verify water pump operation and coolant circulation',
            'Check cooling fan operation and temperature sensors',
            'Inspect for head gasket or internal engine damage'
          ],
          'maintenance_schedule': 'Immediate cooling system repair',
          'monitoring_frequency': 'Continuous temperature monitoring',
          'estimated_repair_time': '3-6 hours',
          'critical_components': ['Radiator', 'Water Pump', 'Thermostat', 'Cooling Fan']
        },
        'MEDIUM': {
          'action': 'URGENT COOLING SYSTEM SERVICE - Cooling system degradation',
          'steps': [
            'Schedule cooling system service within 2 days',
            'Pressure test cooling system for leaks',
            'Flush and replace coolant if contaminated',
            'Inspect radiator fins for blockage',
            'Test thermostat opening temperature',
            'Verify proper fan clutch operation',
            'Check for air pockets in cooling system'
          ],
          'maintenance_schedule': 'Service within 2 days',
          'monitoring_frequency': 'Frequent temperature monitoring',
          'estimated_repair_time': '2-3 hours',
          'critical_components': ['Coolant', 'Thermostat', 'Radiator Cap']
        }
      },
      'fuel system issues': {
        'HIGH': {
          'action': 'IMMEDIATE FUEL SYSTEM INSPECTION - Critical fuel delivery problems',
          'steps': [
            'Check fuel pressure at rail immediately',
            'Test fuel pump operation and delivery volume',
            'Inspect fuel filter and replace if clogged',
            'Verify proper fuel injector operation and spray pattern',
            'Check for fuel leaks (safety first - no ignition sources)',
            'Test fuel pressure regulator operation',
            'Verify fuel quality and check for contamination'
          ],
          'maintenance_schedule': 'Immediate fuel system repair',
          'monitoring_frequency': 'Continuous fuel pressure monitoring',
          'estimated_repair_time': '2-5 hours',
          'critical_components': ['Fuel Pump', 'Fuel Injectors', 'Fuel Filter', 'Pressure Regulator']
        },
        'MEDIUM': {
          'action': 'SCHEDULE FUEL SYSTEM SERVICE - Fuel system performance issues',
          'steps': [
            'Schedule fuel system service within 1 week',
            'Replace fuel filter as preventive maintenance',
            'Clean fuel injectors and check spray patterns',
            'Test fuel pressure under various operating conditions',
            'Check for vacuum leaks affecting fuel trim',
            'Verify proper operation of fuel tank vent system'
          ],
          'maintenance_schedule': 'Service within 1 week',
          'monitoring_frequency': 'Monitor fuel trims and pressure',
          'estimated_repair_time': '1-3 hours',
          'critical_components': ['Fuel Filter', 'Fuel Injectors', 'Fuel Lines']
        }
      },
      'knocking/pinging': {
        'HIGH': {
          'action': 'IMMEDIATE ENGINE SHUTDOWN - Severe engine knocking detected',
          'steps': [
            'Shutdown engine immediately to prevent catastrophic damage',
            'Check fuel quality and octane rating requirements',
            'Verify proper ignition timing and advance curves',
            'Inspect spark plugs for proper heat range and condition',
            'Test knock sensor operation and response',
            'Check for carbon buildup in combustion chambers',
            'Verify proper cooling system operation',
            'Inspect for mechanical damage to pistons/cylinders'
          ],
          'maintenance_schedule': 'Immediate engine diagnosis required',
          'monitoring_frequency': 'Do not operate until repaired',
          'estimated_repair_time': '4-8 hours',
          'critical_components': ['Knock Sensors', 'Spark Plugs', 'Fuel System', 'ECU Timing']
        },
        'MEDIUM': {
          'action': 'URGENT ENGINE INSPECTION - Early knocking signs detected',
          'steps': [
            'Schedule engine inspection within 48 hours',
            'Use higher octane fuel if available',
            'Check and adjust ignition timing if possible',
            'Inspect and replace spark plugs if necessary',
            'Test knock sensor operation and wiring',
            'Check for proper MAF sensor operation',
            'Verify correct air-fuel ratio'
          ],
          'maintenance_schedule': 'Inspection within 2 days',
          'monitoring_frequency': 'Enhanced knock monitoring',
          'estimated_repair_time': '2-4 hours',
          'critical_components': ['Spark Plugs', 'Knock Sensors', 'Fuel Quality']
        }
      },
      'oxygen sensor failure': {
        'HIGH': {
          'action': 'IMMEDIATE OXYGEN SENSOR REPLACEMENT - Critical sensor failure',
          'steps': [
            'Replace faulty oxygen sensor immediately',
            'Check all oxygen sensor wiring and connectors',
            'Verify proper heater circuit operation',
            'Test upstream and downstream sensor signals',
            'Check for exhaust leaks affecting sensor readings',
            'Verify proper fuel trim adjustments',
            'Clear fault codes and test drive'
          ],
          'maintenance_schedule': 'Immediate sensor replacement',
          'monitoring_frequency': 'Continuous fuel trim monitoring',
          'estimated_repair_time': '1-2 hours',
          'critical_components': ['Oxygen Sensors', 'Sensor Wiring', 'Exhaust System']
        },
        'MEDIUM': {
          'action': 'SCHEDULE OXYGEN SENSOR SERVICE - Sensor performance degradation',
          'steps': [
            'Schedule oxygen sensor replacement within 1 week',
            'Test oxygen sensor response time and signal',
            'Check for exhaust leaks near sensor locations',
            'Verify proper air-fuel mixture control',
            'Monitor fuel trim values for abnormalities',
            'Inspect sensor connectors for corrosion'
          ],
          'maintenance_schedule': 'Replacement within 1 week',
          'monitoring_frequency': 'Monitor sensor signals and fuel trims',
          'estimated_repair_time': '1-2 hours',
          'critical_components': ['Oxygen Sensors', 'Exhaust Manifold']
        }
      },
      'throttle body malfunction': {
        'HIGH': {
          'action': 'IMMEDIATE THROTTLE SYSTEM REPAIR - Critical throttle malfunction',
          'steps': [
            'Check throttle position sensor operation and signals',
            'Inspect throttle body for carbon buildup and sticking',
            'Verify proper throttle plate movement and return',
            'Test electronic throttle control system operation',
            'Check for diagnostic trouble codes in ECU',
            'Verify proper idle air control operation',
            'Inspect throttle body wiring and connectors'
          ],
          'maintenance_schedule': 'Immediate throttle system repair',
          'monitoring_frequency': 'Continuous throttle monitoring',
          'estimated_repair_time': '2-3 hours',
          'critical_components': ['Throttle Body', 'TPS Sensor', 'Electronic Throttle Control']
        },
        'MEDIUM': {
          'action': 'SCHEDULE THROTTLE BODY SERVICE - Throttle system issues',
          'steps': [
            'Schedule throttle body cleaning and inspection within 1 week',
            'Clean throttle body and plate thoroughly',
            'Test throttle position sensor voltage range',
            'Verify smooth throttle plate operation',
            'Check for proper idle speed control',
            'Inspect air intake system for leaks'
          ],
          'maintenance_schedule': 'Service within 1 week',
          'monitoring_frequency': 'Monitor throttle response and idle',
          'estimated_repair_time': '1-2 hours',
          'critical_components': ['Throttle Body', 'Throttle Position Sensor']
        }
      },
      'vacuum leak': {
        'HIGH': {
          'action': 'IMMEDIATE VACUUM SYSTEM REPAIR - Critical vacuum leak detected',
          'steps': [
            'Locate and repair vacuum leaks immediately',
            'Check all vacuum hoses and connections',
            'Test intake manifold gaskets for leaks',
            'Verify proper brake booster operation',
            'Check PCV system and related vacuum lines',
            'Test EGR system and vacuum controls',
            'Verify proper fuel trim after repairs'
          ],
          'maintenance_schedule': 'Immediate vacuum system repair',
          'monitoring_frequency': 'Continuous fuel trim monitoring',
          'estimated_repair_time': '2-4 hours',
          'critical_components': ['Vacuum Hoses', 'Intake Manifold Gaskets', 'PCV System']
        },
        'MEDIUM': {
          'action': 'SCHEDULE VACUUM SYSTEM INSPECTION - Minor vacuum leaks suspected',
          'steps': [
            'Schedule vacuum system inspection within 3 days',
            'Perform smoke test to locate vacuum leaks',
            'Check all vacuum hose connections and routing',
            'Test intake manifold for leaks with propane',
            'Verify proper operation of vacuum-controlled devices',
            'Monitor fuel trim values for lean conditions'
          ],
          'maintenance_schedule': 'Inspection within 3 days',
          'monitoring_frequency': 'Monitor fuel trims and idle quality',
          'estimated_repair_time': '1-3 hours',
          'critical_components': ['Vacuum Hoses', 'Intake Manifold']
        }
      },
      'variable valve timing (vvt) fault': {
        'HIGH': {
          'action': 'IMMEDIATE VVT SYSTEM REPAIR - Critical timing system fault',
          'steps': [
            'Check VVT solenoid operation and oil pressure',
            'Test camshaft position sensors and signals',
            'Verify proper timing chain/belt tension and alignment',
            'Inspect VVT phaser mechanism for proper operation',
            'Check engine oil pressure and quality',
            'Verify proper ECU control of VVT system',
            'Test for mechanical timing component wear'
          ],
          'maintenance_schedule': 'Immediate VVT system repair',
          'monitoring_frequency': 'Do not operate if timing is compromised',
          'estimated_repair_time': '4-8 hours',
          'critical_components': ['VVT Solenoids', 'Timing Components', 'Oil Control Valves']
        },
        'MEDIUM': {
          'action': 'URGENT VVT SYSTEM INSPECTION - VVT performance issues',
          'steps': [
            'Schedule VVT system inspection within 2 days',
            'Test VVT solenoid operation and resistance',
            'Check engine oil pressure and flow to VVT system',
            'Verify proper camshaft timing and phaser operation',
            'Test related sensors (cam position, crank position)',
            'Check for diagnostic trouble codes in ECU'
          ],
          'maintenance_schedule': 'Inspection within 2 days',
          'monitoring_frequency': 'Monitor engine performance and timing',
          'estimated_repair_time': '2-4 hours',
          'critical_components': ['VVT Solenoids', 'Oil Control', 'Timing Sensors']
        }
      }
    }

    # Determine which specific fault we're dealing with
    fault_category = self.categorize_fault(fault_lower)

    # Get recommendations for the specific fault category and priority
    if fault_category in fault_recommendations and priority in fault_recommendations[fault_category]:
      return fault_recommendations[fault_category][priority]
    else:
      # Default recommendations for unknown fault types
      return self.get_default_recommendations(priority)

  def categorize_fault(self, fault_name):
    """Categorize fault into specific types based on exact fault guide names"""
    fault_lower = fault_name.lower()

    # Exact matching for the 8 specific fault types
    if any(keyword in fault_lower for keyword in ['battery', 'electrical']):
      return 'battery/electrical issues'
    elif any(keyword in fault_lower for keyword in ['cooling', 'overheat']):
      return 'cooling system failure'
    elif any(keyword in fault_lower for keyword in ['fuel system', 'fuel injection']):
      return 'fuel system issues'
    elif any(keyword in fault_lower for keyword in ['knocking', 'pinging', 'detonation']):
      return 'knocking/pinging'
    elif any(keyword in fault_lower for keyword in ['oxygen sensor', 'o2 sensor']):
      return 'oxygen sensor failure'
    elif any(keyword in fault_lower for keyword in ['throttle body', 'throttle malfunction']):
      return 'throttle body malfunction'
    elif any(keyword in fault_lower for keyword in ['vacuum leak']):
      return 'vacuum leak'
    elif any(keyword in fault_lower for keyword in ['variable valve timing', 'vvt']):
      return 'variable valve timing (vvt) fault'
    else:
      # If no exact match, try to find the closest match
      return self.find_closest_fault_match(fault_lower)

  def find_closest_fault_match(self, fault_name):
    """Find the closest matching fault from the 8 specific types"""
    fault_keywords = {
      'battery/electrical issues': ['battery', 'electrical', 'charging', 'alternator', 'starter'],
      'cooling system failure': ['cooling', 'overheat', 'radiator', 'thermostat', 'water pump'],
      'fuel system issues': ['fuel', 'injection', 'injector', 'pump', 'filter'],
      'knocking/pinging': ['knock', 'ping', 'detonation', 'combustion'],
      'oxygen sensor failure': ['oxygen', 'o2', 'sensor', 'lambda'],
      'throttle body malfunction': ['throttle', 'tps', 'butterfly', 'plate'],
      'vacuum leak': ['vacuum', 'leak', 'manifold', 'suction'],
      'variable valve timing (vvt) fault': ['vvt', 'variable valve', 'timing', 'camshaft', 'phaser']
    }

    best_match = 'fuel system issues' # Default fallback
    best_score = 0

    for fault_type, keywords in fault_keywords.items():
      score = sum(1 for keyword in keywords if keyword in fault_name)
      if score > best_score:
        best_score = score
        best_match = fault_type

    print(f"⚠️ No exact fault match found. Using closest match: {best_match}")
    return best_match

  def get_default_recommendations(self, priority):
    """Get default recommendations for unknown fault types"""
    if priority == 'HIGH':
      return {
        'action': 'IMMEDIATE ACTION REQUIRED - Critical system fault detected',
        'steps': [
          'Shutdown system for immediate safety inspection',
          'Contact technical support or maintenance team',
          'Review all system parameters and logs',
          'Perform comprehensive system diagnostics',
          'Prepare for potential component replacement'
        ],
        'maintenance_schedule': 'Immediate professional inspection required',
        'monitoring_frequency': 'Continuous monitoring until resolved',
        'estimated_repair_time': 'Unknown - requires diagnosis',
        'critical_components': ['Requires professional diagnosis']
      }
    else:
      return {
        'action': 'SCHEDULE INSPECTION - System anomaly detected',
        'steps': [
          'Schedule comprehensive inspection within 1 week',
          'Monitor all system parameters closely',
          'Document any unusual behavior or trends',
          'Review operating conditions and recent changes',
          'Prepare maintenance plan based on inspection results'
        ],
        'maintenance_schedule': 'Inspection within 1 week',
        'monitoring_frequency': 'Enhanced monitoring until inspection',
        'estimated_repair_time': 'Unknown - requires diagnosis',
        'critical_components': ['Requires professional diagnosis']
      }

  def make_final_decision(self, results):
    """Make final fault decision based on all analyses"""
    fault_indicators = []
    confidence_factors = []

    # Check anomaly detection
    anomaly_percent = results['anomaly_detection']['anomaly_percentage']
    if anomaly_percent > 20:
      fault_indicators.append(f"High anomaly rate ({anomaly_percent:.1f}%)")
      confidence_factors.append(min(anomaly_percent / 100, 1.0))

    # Check fault classification
    if 'fault_classification' in results and results['fault_classification']['fault_probability_mean'] > 0:
      fault_prob = results['fault_classification']['fault_probability_mean']
      if fault_prob > 0.7:
        fault_indicators.append(f"High fault probability ({fault_prob:.1%})")
        confidence_factors.append(fault_prob)

    # Check statistical changes
    significant_changes = sum(1 for stats in results['statistical_comparison'].values()
                              if stats.get('significant_change', False))
    total_params = len(results['statistical_comparison'])

    if total_params > 0:
      change_ratio = significant_changes / total_params
      if change_ratio > 0.3:
        fault_indicators.append(f"Multiple parameter changes ({change_ratio:.1%})")
        confidence_factors.append(change_ratio)

    # Check knocking patterns (for knocking faults)
    knocking_patterns = results.get('knocking_patterns', [])
    if knocking_patterns:
      fault_indicators.extend(knocking_patterns)
      confidence_factors.append(0.8)

    # Check forecasting predictions
    if 'fault_forecasting' in results and results['fault_forecasting']:
      forecast_info = results['fault_forecasting']
      if forecast_info['earliest_predicted_fault']:
        fault_pred = forecast_info['earliest_predicted_fault']
        fault_indicators.append(f"Fault predicted in {fault_pred['minutes_until_fault']:.1f} minutes")
        confidence_factors.append(0.9)

    # Calculate overall confidence
    overall_confidence = np.mean(confidence_factors) if confidence_factors else 0.0

    # Decision logic
    if len(fault_indicators) >= 2 or overall_confidence > 0.7:
      fault_detected = True
      priority = 'HIGH' if overall_confidence > 0.8 else 'MEDIUM'
    else:
      fault_detected = False
      priority = 'LOW'

    return {
      'fault_detected': fault_detected,
      'confidence': overall_confidence,
      'priority': priority,
      'indicators': fault_indicators,
      'recommendation': self.generate_recommendation(fault_detected, priority, self.target_fault)
    }

  def comprehensive_analysis(self):
    """Perform comprehensive fault analysis with extended forecasting"""
    print("\n" + "="*50)
    print("COMPREHENSIVE FAULT ANALYSIS WITH EXTENDED FORECASTING")
    print("="*50)

    # Prepare focused data
    X_normal, X_faulty, X_analysis, used_columns = self.prepare_focused_data()

    # Ensure all datasets have consistent features
    X_normal_consistent, X_faulty_consistent, X_analysis_consistent, consistent_columns = self.ensure_consistent_features(
      X_normal, X_analysis, X_faulty
    )

    results = {
      'fault_name': self.target_fault,
      'analysis_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
      'target_parameters': self.target_parameters,
      'used_columns': used_columns,
      'consistent_columns': consistent_columns,
      'forecast_config': self.forecast_config
    }

    # 1. Anomaly Detection
    print("\n1. 🎯 ANOMALY DETECTION")
    anomaly_results = self.fault_analyzer.perform_anomaly_detection(X_normal_consistent, X_analysis_consistent)
    results['anomaly_detection'] = anomaly_results

    # 2. Fault Classification
    print("\n2. 🎯 FAULT CLASSIFICATION")
    if X_faulty_consistent is not None and len(X_faulty_consistent) > 0:
      classifier = self.fault_analyzer.build_fault_classifier(X_normal_consistent, X_faulty_consistent)
      if classifier is not None:
        try:
          X_analysis_scaled = self.scaler_classifier.transform(X_analysis_consistent)
          fault_probs = classifier.predict_proba(X_analysis_scaled)[:, 1]

          results['fault_classification'] = {
            'fault_probability_mean': np.mean(fault_probs),
            'fault_detected': np.mean(fault_probs) > 0.5,
            'confidence': np.mean(fault_probs),
            'feature_importance': self.feature_importance.to_dict('records') if self.feature_importance is not None else []
          }
          print("✓ Fault classification completed successfully")
        except Exception as e:
          print(f"⚠️ Fault classification prediction failed: {e}")
          results['fault_classification'] = {
            'fault_probability_mean': 0.0,
            'fault_detected': False,
            'confidence': 0.0,
            'feature_importance': []
          }
      else:
        print(" ⚠️ Fault classifier training failed")
        results['fault_classification'] = {
          'fault_probability_mean': 0.0,
          'fault_detected': False,
          'confidence': 0.0,
          'feature_importance': []
        }
    else:
      print(" ℹ️ Skipping fault classification - no faulty data available")
      results['fault_classification'] = {
        'fault_probability_mean': 0.0,
        'fault_detected': False,
        'confidence': 0.0,
        'feature_importance': []
      }

    # 3. Statistical Comparison
    print("\n3. 🎯 STATISTICAL COMPARISON")
    statistical_results = self.fault_analyzer.statistical_comparison(X_normal_consistent, X_analysis_consistent)
    results['statistical_comparison'] = statistical_results

    # 4. Knocking Pattern Detection
    print("\n4. 🎯 KNOCKING PATTERN DETECTION")
    knocking_indicators = self.fault_analyzer.detect_knocking_patterns(self.analysis_data)
    results['knocking_patterns'] = knocking_indicators

    # 5. EXTENDED FAULT FORECASTING
    print("\n5. 🔮 EXTENDED FAULT FORECASTING")
    forecast_results = self.forecasting.predict_fault_timing(forecast_steps=self.forecast_config['short_term_steps'])
    results['fault_forecasting'] = forecast_results

    # 6. Combined Decision
    print("\n6. 🎯 COMBINED FAULT DECISION")
    combined_decision = self.fault_analyzer.make_final_decision(results)
    results['final_decision'] = combined_decision

    self.combined_results = results
    return results

  def analyze_single_fault(self, normal_file, faulty_file, fault_guide_file, analysis_file):
    """Main analysis method - ADDED BACK THIS MISSING METHOD"""
    try:
      print("🚀 ADVANCED FAULT ANALYSIS SYSTEM WITH EXTENDED FORECASTING")
      print("=" * 60)

      # Load files - ignore first two columns for data files but not for fault guide
      print("\n1. Loading data files...")
      self.normal_data = self.load_file(normal_file, "normal operation", ignore_first_two=True)
      if self.normal_data is None:
        raise Exception(f"Failed to load normal operation file: {normal_file}")

      self.faulty_data = self.load_file(faulty_file, "faulty operation", ignore_first_two=True) if faulty_file and os.path.exists(faulty_file) else None
      if faulty_file and self.faulty_data is None:
        print(f"⚠️ Warning: Could not load faulty operation file: {faulty_file}")

      self.fault_guide_data = self.load_file(fault_guide_file, "fault guide", ignore_first_two=False)
      if self.fault_guide_data is None:
        raise Exception(f"Failed to load fault guide file: {fault_guide_file}")

      self.analysis_data = self.load_file(analysis_file, "analysis", ignore_first_two=True)
      if self.analysis_data is None:
        raise Exception(f"Failed to load analysis file: {analysis_file}")

      # Extract fault information
      print("\n2. Reading fault definitions...")
      self.extract_faults_from_guide()
      self.select_target_fault()

      # Extract target parameters
      print("\n3. Extracting target parameters...")
      self.extract_fault_parameters()

      # Find matching column names
      print("\n4. Finding matching columns...")
      self.find_actual_column_names()

      # Perform analysis
      print("\n5. Starting comprehensive analysis...")
      results = self.comprehensive_analysis()

      return results

    except Exception as e:
      raise Exception(f"Fault analysis failed: {str(e)}")

  def generate_report(self, results):
    """Generate comprehensive analysis report with extended forecasting"""
    print("\n" + "="*70)
    print("COMPREHENSIVE FAULT ANALYSIS REPORT WITH EXTENDED FORECASTING")
    print("="*70)

    print(f"\n🎯 TARGET FAULT: {results['fault_name']}")
    print(f"📅 Analysis Time: {results['analysis_timestamp']}")
    print(f"🎯 Target Parameters: {results['target_parameters']}")
    print(f"🔧 Parameters Used: {results['used_columns']}")
    print(f"🔍 Consistent Columns: {results['consistent_columns']}")

    # Extended Forecasting Results
    if 'fault_forecasting' in results and results['fault_forecasting']:
      forecast_info = results['fault_forecasting']
      print(f"\n🔮 EXTENDED FORECASTING RESULTS:")

      if 'extended_forecasts' in forecast_info and forecast_info['extended_forecasts']:
        print(f" Multi-timeframe analysis completed:")
        for param, extended_data in forecast_info['extended_forecasts'].items():
          print(f" • {param}: {len(extended_data)} timeframes analyzed")

      if forecast_info['earliest_predicted_fault']:
        fault_pred = forecast_info['earliest_predicted_fault']
        warning = fault_pred['warning']

        # Convert to appropriate time unit
        minutes = fault_pred['minutes_until_fault']
        if minutes < 60:
          time_display = f"{minutes:.1f} minutes"
        elif minutes < 1440:
          time_display = f"{minutes/60:.1f} hours"
        else:
          time_display = f"{minutes/1440:.1f} days"

        print(f" 🚨 EARLIEST PREDICTED FAULT:")
        print(f" • Parameter: {fault_pred['parameter']}")
        print(f" • Time until fault: {time_display}")
        print(f" • Timeframe: {fault_pred['timeframe'].replace('_', ' ')}")
        print(f" • Severity: {warning['severity']}")
        print(f" • Type: {warning['type']}")
      else:
        print(" ✅ No critical faults predicted within extended forecast horizon")

    # Final Decision
    decision = results['final_decision']
    print(f"\n🔍 FINAL ANALYSIS RESULT:")
    if decision['fault_detected']:
      print(f"🔴 FAULT DETECTED - {results['fault_name']}")
    else:
      print("🟢 NO FAULT DETECTED")

    print(f" Confidence: {decision['confidence']:.1%}")
    print(f" Priority: {decision['priority']}")
    print(f" Indicators:")
    for indicator in decision['indicators']:
      print(f" • {indicator}")

    # Enhanced Fault-Specific Recommendations
    recommendation = decision['recommendation']
    print(f"\n🛠️ FAULT-SPECIFIC MAINTENANCE RECOMMENDATIONS:")
    print(f" 📋 Action Required: {recommendation['action']}")
    print(f" ⚡ Priority Level: {decision['priority']}")
    print(f" 📅 Maintenance Schedule: {recommendation['maintenance_schedule']}")
    print(f" ⏱️ Estimated Repair Time: {recommendation['estimated_repair_time']}")
    print(f" 👀 Monitoring Frequency: {recommendation['monitoring_frequency']}")
    print(f" 🔧 Critical Components to Check:")
    for component in recommendation['critical_components']:
      print(f" • {component}")
    print(f" 📝 Recommended Steps:")
    for i, step in enumerate(recommendation['steps'], 1):
      print(f" {i}. {step}")

    return results

import argparse

class Forecasting:
    def __init__(self, analyzer):
        self.analyzer = analyzer

    def create_time_series_data(self, data, time_column=None):
        return self.analyzer.create_time_series_data(data, time_column)

    def prepare_forecasting_data(self, target_parameter):
        return self.analyzer.prepare_forecasting_data(target_parameter)

    def create_features(self, series, n_lags=7, n_features=5):
        return self.analyzer.create_features(series, n_lags, n_features)

    def train_forecasting_models(self, target_parameter, forecast_steps=None):
        return self.analyzer.train_forecasting_models(target_parameter, forecast_steps)

    def generate_forecasts(self, model, series, forecast_steps, n_lags=7):
        return self.analyzer.generate_forecasts(model, series, forecast_steps, n_lags)

    def detect_fault_trends(self, forecasts, actual_data, threshold_std=2.0):
        return self.analyzer.detect_fault_trends(forecasts, actual_data, threshold_std)

    def perform_extended_forecasting(self, target_parameter):
        return self.analyzer.perform_extended_forecasting(target_parameter)

    def predict_fault_timing(self, target_parameters=None, forecast_steps=None):
        return self.analyzer.predict_fault_timing(target_parameters, forecast_steps)

def main():
  parser = argparse.ArgumentParser(description="Advanced Fault Analyzer")
  parser.add_argument("--normal-file", default="normal.xlsx", help="Path to the normal operation data file.")
  parser.add_argument("--faulty-file", default=None, help="Path to the faulty operation data file (optional).")
  parser.add_argument("--fault-guide-file", default="fault_guide.xlsx", help="Path to the fault guide file.")
  parser.add_argument("--analysis-file", default="analysis.xlsx", help="Path to the current data for analysis.")
  parser.add_argument("--save-report", action="store_true", help="Save the analysis report to a file.")
  args = parser.parse_args()

  analyzer = AdvancedFaultAnalyzer()

  print("ADVANCED SINGLE-FAULT PREDICTIVE ANALYSIS WITH EXTENDED FORECASTING")
  print("=" * 60)
  print("Focused analysis using target parameters from fault guide")
  print("Includes multi-timeframe forecasting: 7-second, 1-hour, 24-hour, 30-day")
  print("=" * 60)

  try:
    print("\nStarting advanced fault analysis with extended forecasting...")
    results = analyzer.analyze_single_fault(
      args.normal_file,
      args.faulty_file,
      args.fault_guide_file,
      args.analysis_file
    )

    # Generate report
    analyzer.generate_report(results)

    # Save results
    if args.save_report:
      timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
      fault_name = sanitize_filename(results['fault_name'])
      report_file = f"{fault_name}_analysis_{timestamp}.txt"

      os.makedirs("analysis_reports", exist_ok=True)
      report_path = os.path.join("analysis_reports", report_file)

      with open(report_path, 'w', encoding='utf-8') as f:
        f.write("ADVANCED FAULT ANALYSIS REPORT WITH EXTENDED FORECASTING\n")
        f.write("=" * 60 + "\n")
        f.write(f"Fault: {results['fault_name']}\n")
        f.write(f"Analysis Time: {results['analysis_timestamp']}\n")
        f.write(f"Target Parameters: {results['target_parameters']}\n")
        f.write(f"Parameters Used: {results['used_columns']}\n")
        f.write(f"Consistent Columns: {results['consistent_columns']}\n\n")

        # Write extended forecasting results
        if 'fault_forecasting' in results and results['fault_forecasting']:
          forecast_info = results['fault_forecasting']
          f.write("EXTENDED FORECASTING RESULTS:\n")

          if 'extended_forecasts' in forecast_info:
            f.write("Multi-timeframe Analysis:\n")
            for param, extended_data in forecast_info['extended_forecasts'].items():
              f.write(f" {param}:\n")
              for timeframe in extended_data.keys():
                f.write(f" - {timeframe.replace('_', ' ')}\n")

          if forecast_info['earliest_predicted_fault']:
            fault_pred = forecast_info['earliest_predicted_fault']
            warning = fault_pred['warning']
            minutes = fault_pred['minutes_until_fault']

            if minutes < 60:
              time_display = f"{minutes:.1f} minutes"
            elif minutes < 1440:
              time_display = f"{minutes/60:.1f} hours"
            else:
              time_display = f"{minutes/1440:.1f} days"

            f.write("EARLIEST PREDICTED FAULT:\n")
            f.write(f" Parameter: {fault_pred['parameter']}\n")
            f.write(f" Time until fault: {time_display}\n")
            f.write(f" Timeframe: {fault_pred['timeframe']}\n")
            f.write(f" Severity: {warning['severity']}\n")
            f.write(f" Type: {warning['type']}\n")
          else:
            f.write("No critical faults predicted within extended forecast horizon\n")

        decision = results['final_decision']
        if decision['fault_detected']:
          f.write("\nRESULT: FAULT DETECTED\n")
          f.write(f"Confidence: {decision['confidence']:.1%}\n")
          f.write(f"Priority: {decision['priority']}\n\n")
          f.write("Indicators:\n")
          for indicator in decision['indicators']:
            f.write(f" • {indicator}\n")
        else:
          f.write("\nRESULT: NO FAULT DETECTED\n")
          f.write(f"Confidence: {decision['confidence']:.1%}\n\n")

        f.write("\nRecommendations:\n")
        rec = decision['recommendation']
        f.write(f"Action: {rec['action']}\n")
        f.write(f"Maintenance Schedule: {rec['maintenance_schedule']}\n")
        f.write(f"Estimated Repair Time: {rec['estimated_repair_time']}\n")
        f.write(f"Monitoring Frequency: {rec['monitoring_frequency']}\n")
        f.write("Critical Components:\n")
        for component in rec['critical_components']:
          f.write(f" • {component}\n")
        f.write("Steps:\n")
        for step in rec['steps']:
          f.write(f" • {step}\n")

      print(f"✓ Report saved as: {report_path}")

    print(f"\n📊 Visualization files saved in:")
    print(f" - forecasting_plots/")
    print(f" - model_comparison/")
    print(f" - extended_forecasts/")

  except Exception as e:
    print(f"\n❌ Error: {str(e)}")
    import traceback
    traceback.print_exc()

if __name__ == "__main__":
  main()
