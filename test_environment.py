"""
Quick Test Script for Binary Classification Project
This script verifies that all dependencies are installed correctly
and performs a quick sanity check of the model architecture.
"""

import sys

def test_imports():
    """Test if all required packages can be imported."""
    print("=" * 80)
    print("TESTING PACKAGE IMPORTS")
    print("=" * 80)
    
    packages = {
        'pandas': 'Data manipulation',
        'numpy': 'Numerical operations',
        'sklearn': 'Machine learning utilities',
        'matplotlib': 'Plotting',
        'seaborn': 'Statistical visualization',
        'tensorflow': 'Deep learning framework'
    }
    
    failed = []
    for package, description in packages.items():
        try:
            __import__(package)
            print(f"✓ {package:15s} - {description}")
        except ImportError as e:
            print(f"✗ {package:15s} - FAILED: {e}")
            failed.append(package)
    
    if failed:
        print(f"\n❌ {len(failed)} package(s) failed to import: {', '.join(failed)}")
        return False
    else:
        print(f"\n✅ All packages imported successfully!")
        return True

def test_tensorflow():
    """Test TensorFlow installation and basic functionality."""
    print("\n" + "=" * 80)
    print("TESTING TENSORFLOW")
    print("=" * 80)
    
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        print(f"TensorFlow version: {tf.__version__}")
        print(f"Keras version: {keras.__version__}")
        print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
        
        # Create a simple model to test
        model = keras.Sequential([
            keras.layers.Dense(64, activation='relu', input_shape=(8,)),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(16, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        print(f"\n✅ TensorFlow is working correctly!")
        print(f"Test model created with {model.count_params():,} parameters")
        return True
        
    except Exception as e:
        print(f"\n❌ TensorFlow test failed: {e}")
        return False

def test_data_loading():
    """Test if we can load the dataset."""
    print("\n" + "=" * 80)
    print("TESTING DATA LOADING")
    print("=" * 80)
    
    try:
        import pandas as pd
        
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        column_names = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
        ]
        
        df = pd.read_csv(url, names=column_names)
        print(f"✅ Dataset loaded successfully!")
        print(f"Shape: {df.shape}")
        print(f"Features: {df.shape[1] - 1}")
        print(f"Samples: {df.shape[0]}")
        return True
        
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("DEEP LEARNING BINARY CLASSIFICATION - ENVIRONMENT TEST")
    print("=" * 80)
    print()
    
    results = []
    results.append(("Package Imports", test_imports()))
    results.append(("TensorFlow", test_tensorflow()))
    results.append(("Data Loading", test_data_loading()))
    
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:20s}: {status}")
    
    all_passed = all(result[1] for result in results)
    
    if all_passed:
        print("\n" + "=" * 80)
        print("🎉 ALL TESTS PASSED! You're ready to run the notebook.")
        print("=" * 80)
        print("\nNext steps:")
        print("1. Run: jupyter notebook")
        print("2. Open: binary_classification.ipynb")
        print("3. Execute all cells (Cell → Run All)")
        return 0
    else:
        print("\n" + "=" * 80)
        print("⚠️  SOME TESTS FAILED")
        print("=" * 80)
        print("\nPlease install missing dependencies:")
        print("pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(main())
