#!/usr/bin/env python3
"""
Runtime Witness Integration Example

Demonstrates how to integrate the runtime witness capture system into your experiments:
- Using decorators for simple functions
- Using context managers for complex workflows  
- Integrating with existing experiment pipelines
- Creating baselines for contamination detection
- Validating execution integrity

This shows practical usage patterns for the contamination protocol Step 5.
"""

import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Add tools to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'tools'))

from witness_runtime import witness_runtime, capture_runtime_witnesses, RuntimeWitness
from witness_merger import WitnessMerger, BaselineManager as MergerBaselineManager
from witness_validator import WitnessValidator
from witness_baseline import BaselineManager


def create_sample_data():
    """Create sample data for demonstration."""
    data_dir = Path("artifacts/demo_data")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample CSV
    csv_data = pd.DataFrame({
        'feature_1': np.random.randn(100),
        'feature_2': np.random.randn(100),
        'target': np.random.randint(0, 2, 100)
    })
    csv_path = data_dir / "sample_dataset.csv"
    csv_data.to_csv(csv_path, index=False)
    
    # Create config JSON
    config_data = {
        'model_type': 'random_forest',
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': 42
    }
    config_path = data_dir / "model_config.json"
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=2)
    
    return csv_path, config_path


# Example 1: Simple function with decorator
@witness_runtime("ml_experiment", "artifacts/witnesses")
def simple_ml_experiment():
    """Simple ML experiment with runtime witness capture."""
    
    print("🧪 Running simple ML experiment...")
    
    # Load data (will be tracked)
    csv_path, config_path = create_sample_data()
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = json.load(f)
    print(f"Loaded config: {config['model_type']}")
    
    # Load dataset
    data = pd.read_csv(csv_path)
    print(f"Loaded dataset: {data.shape}")
    
    # Simple processing (imports will be tracked)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    
    X = data[['feature_1', 'feature_2']]
    y = data['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config['random_state']
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        random_state=config['random_state']
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print(f"✅ Model accuracy: {accuracy:.3f}")
    
    return {
        'accuracy': accuracy,
        'model_type': config['model_type'],
        'data_shape': data.shape
    }


# Example 2: Complex workflow with context manager
def complex_ml_pipeline():
    """Complex ML pipeline with manual witness control."""
    
    print("\n🔬 Running complex ML pipeline with witness capture...")
    
    with capture_runtime_witnesses("complex_pipeline", "artifacts/witnesses") as run_id:
        print(f"Witness capture started for run: {run_id}")
        
        # Stage 1: Data preparation
        print("📊 Stage 1: Data preparation")
        csv_path, config_path = create_sample_data()
        
        # Load multiple data sources
        data1 = pd.read_csv(csv_path)
        
        # Create additional synthetic dataset
        data2_path = Path("artifacts/demo_data/synthetic_data.csv")
        data2 = pd.DataFrame({
            'feature_3': np.random.randn(50),
            'feature_4': np.random.randn(50),
            'target': np.random.randint(0, 2, 50)
        })
        data2.to_csv(data2_path, index=False)
        data2_loaded = pd.read_csv(data2_path)
        
        # Stage 2: Feature engineering
        print("⚙️  Stage 2: Feature engineering")
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        
        # Combine datasets
        combined_data = pd.concat([
            data1[['feature_1', 'feature_2', 'target']],
            data2_loaded[['feature_3', 'feature_4', 'target']].rename(columns={
                'feature_3': 'feature_1', 'feature_4': 'feature_2'
            })
        ], ignore_index=True)
        
        # Feature scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(combined_data[['feature_1', 'feature_2']])
        
        # Dimensionality reduction
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        # Stage 3: Model training and evaluation
        print("🤖 Stage 3: Model training")
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        
        y = combined_data['target']
        
        models = {
            'random_forest': RandomForestClassifier(n_estimators=50, random_state=42),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=50, random_state=42),
            'logistic_regression': LogisticRegression(random_state=42)
        }
        
        results = {}
        for name, model in models.items():
            scores = cross_val_score(model, X_pca, y, cv=3, scoring='accuracy')
            results[name] = {
                'mean_accuracy': scores.mean(),
                'std_accuracy': scores.std()
            }
            print(f"  {name}: {scores.mean():.3f} ± {scores.std():.3f}")
        
        print(f"✅ Complex pipeline completed for run: {run_id}")
        
        return results


# Example 3: Production integration pattern  
class ExperimentRunner:
    """Example of integrating witness capture into an experiment class."""
    
    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.witness_dir = Path("artifacts/witnesses")
        self.witness_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize witness components
        self.witness = RuntimeWitness(str(self.witness_dir))
        self.merger = WitnessMerger("provenance/xrun")
        self.validator = WitnessValidator()
        self.baseline_manager = BaselineManager("provenance/baselines")
    
    def run_experiment(self, config: dict, validate_against_baseline: str = None):
        """Run experiment with full provenance tracking."""
        
        run_id = f"{self.experiment_name}_{int(time.time())}"
        print(f"\n🔬 Starting experiment: {run_id}")
        
        # Start witness capture
        self.witness.start_capture(run_id)
        
        try:
            # Run the actual experiment
            results = self._execute_experiment(config)
            
            # Stop witness capture
            witness_files = self.witness.stop_capture()
            print(f"📊 Captured {len(witness_files)} witness files")
            
            # Create mock XBOM for demonstration
            xbom_path = self._create_mock_xbom()
            
            # Merge witnesses with XBOM
            xrun_path = self.merger.merge_witnesses(
                xbom_path, witness_files, run_id, self.experiment_name
            )
            print(f"🔗 Merged provenance to: {Path(xrun_path).name}")
            
            # Validate execution
            validation_result = self.validator.validate_witnesses(xrun_path)
            print(f"✅ Validation: {'PASS' if validation_result.valid else 'FAIL'}")
            print(f"   - Confidence: {validation_result.confidence:.2%}")
            print(f"   - Contamination: {validation_result.contamination_score:.3f}")
            print(f"   - Integrity: {validation_result.integrity_score:.3f}")
            
            # Baseline validation if requested
            if validate_against_baseline:
                try:
                    baseline_report = self.baseline_manager.validate_execution(
                        xrun_path, validate_against_baseline
                    )
                    drift_result = baseline_report['drift_analysis']
                    print(f"📏 Baseline drift: {drift_result['drift_severity']} "
                          f"(score: {drift_result['drift_score']:.3f})")
                    
                    if drift_result['action_required'] != 'none':
                        print(f"⚠️  Action required: {drift_result['action_required']}")
                        
                except Exception as e:
                    print(f"⚠️  Baseline validation failed: {e}")
            
            return {
                'experiment_results': results,
                'provenance': {
                    'run_id': run_id,
                    'xrun_path': xrun_path,
                    'validation_result': validation_result,
                    'witness_files': witness_files
                }
            }
            
        except Exception as e:
            # Ensure witness capture is stopped even on failure
            try:
                self.witness.stop_capture()
            except:
                pass
            raise e
    
    def _execute_experiment(self, config: dict) -> dict:
        """Execute the actual experiment logic."""
        
        # Data loading
        csv_path, config_path = create_sample_data()
        data = pd.read_csv(csv_path)
        
        # Model training
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score
        
        X = data[['feature_1', 'feature_2']]
        y = data['target']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=config.get('random_state', 42)
        )
        
        model = RandomForestClassifier(
            n_estimators=config.get('n_estimators', 100),
            random_state=config.get('random_state', 42)
        )
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        return {
            'accuracy': accuracy,
            'config': config,
            'data_shape': data.shape,
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
    
    def _create_mock_xbom(self) -> str:
        """Create mock XBOM for demonstration."""
        xbom_path = self.witness_dir / "mock.xbom.json"
        
        xbom_data = {
            "dependencies": {
                "pandas": {"version": "2.0.0", "source": "pypi"},
                "numpy": {"version": "1.24.0", "source": "pypi"},
                "sklearn": {"version": "1.3.0", "source": "pypi"}
            },
            "files": {},
            "generated_by": "mock_xbom_generator",
            "timestamp": time.time()
        }
        
        with open(xbom_path, 'w') as f:
            json.dump(xbom_data, f, indent=2)
        
        return str(xbom_path)
    
    def create_baseline(self, clean_run_xruns: list, baseline_name: str):
        """Create baseline from clean runs."""
        return self.baseline_manager.initialize_baseline(
            clean_run_xruns, baseline_name, 
            f"Baseline for {self.experiment_name}"
        )


def demonstrate_baseline_creation():
    """Demonstrate baseline creation and validation."""
    
    print("\n📏 Demonstrating baseline creation and validation...")
    
    runner = ExperimentRunner("baseline_demo")
    
    # Run several clean experiments
    clean_runs = []
    for i in range(3):
        config = {
            'n_estimators': 50,
            'random_state': 42 + i
        }
        
        print(f"\n🧪 Running clean experiment {i+1}/3...")
        result = runner.run_experiment(config)
        clean_runs.append(result['provenance']['xrun_path'])
    
    # Create baseline from clean runs
    print("\n📊 Creating baseline from clean runs...")
    baseline_path = runner.create_baseline(clean_runs, "demo_baseline")
    print(f"✅ Baseline created: {Path(baseline_path).name}")
    
    # Test new experiment against baseline
    print("\n🔍 Testing new experiment against baseline...")
    test_config = {'n_estimators': 75, 'random_state': 999}  # Slightly different
    test_result = runner.run_experiment(test_config, "demo_baseline")
    
    return test_result


def main():
    """Main demonstration function."""
    
    print("🚀 Runtime Witness Integration Examples")
    print("=" * 50)
    
    # Example 1: Simple decorator usage
    print("\n1️⃣ Example 1: Simple decorator usage")
    result1 = simple_ml_experiment()
    print(f"   Result: {result1}")
    
    # Example 2: Complex context manager usage
    print("\n2️⃣ Example 2: Complex context manager usage")
    result2 = complex_ml_pipeline()
    print(f"   Results: {len(result2)} models evaluated")
    
    # Example 3: Production class integration
    print("\n3️⃣ Example 3: Production integration")
    runner = ExperimentRunner("production_demo")
    config = {'n_estimators': 100, 'random_state': 42}
    result3 = runner.run_experiment(config)
    print(f"   Accuracy: {result3['experiment_results']['accuracy']:.3f}")
    
    # Example 4: Baseline creation and validation
    print("\n4️⃣ Example 4: Baseline creation and validation")
    result4 = demonstrate_baseline_creation()
    
    print("\n🎉 All examples completed successfully!")
    print("\nGenerated artifacts:")
    
    # Show generated files
    artifacts_dir = Path("artifacts")
    if artifacts_dir.exists():
        witness_files = list(artifacts_dir.glob("witnesses/*.json"))
        provenance_files = list(Path("provenance").glob("**/*.json")) if Path("provenance").exists() else []
        
        print(f"  📁 Witness files: {len(witness_files)}")
        print(f"  📁 Provenance files: {len(provenance_files)}")
        
        if witness_files:
            print("  Latest witness files:")
            for f in sorted(witness_files)[-3:]:
                print(f"    - {f.name}")
        
        if provenance_files:
            print("  Latest provenance files:")
            for f in sorted(provenance_files)[-3:]:
                print(f"    - {f.name}")


if __name__ == "__main__":
    main()