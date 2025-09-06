#!/usr/bin/env python3
"""
XBOM System Integration Test

Comprehensive test of the XBOM static scanner system:
1. Scans example experiments
2. Validates generated XBOMs
3. Tests signature verification
4. Checks schema compliance
"""

import sys
import json
import subprocess
from pathlib import Path
import tempfile
import shutil
import logging


def setup_test_logging():
    """Configure logging for tests"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def test_scanner_installation():
    """Test if XBOM scanner is properly installed"""
    logger = logging.getLogger(__name__)
    
    scanner_path = Path("tools/xbom_static_scan.py")
    if not scanner_path.exists():
        logger.error("XBOM scanner not found at tools/xbom_static_scan.py")
        return False
        
    logger.info("✓ XBOM scanner found")
    return True


def test_experiment_scanning():
    """Test scanning of example experiments"""
    logger = logging.getLogger(__name__)
    
    # Test with example experiment
    experiment_path = Path("experiments/example_ml_experiment.py")
    if not experiment_path.exists():
        logger.error("Example experiment not found")
        return False
        
    # Run scanner on single file
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "test_output"
        
        cmd = [
            "python3", "tools/xbom_static_scan.py",
            "--single-file", str(experiment_path),
            "--output-dir", str(output_path),
            "--verbose"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info("✓ Single file scanning successful")
            
            # Check if XBOM was generated
            xbom_file = output_path / "example_ml_experiment.json"
            if xbom_file.exists():
                logger.info("✓ XBOM file generated successfully")
                return xbom_file
            else:
                logger.error("XBOM file not generated")
                return False
                
        except subprocess.CalledProcessError as e:
            logger.error(f"Scanner failed: {e}")
            logger.error(f"stdout: {e.stdout}")
            logger.error(f"stderr: {e.stderr}")
            return False


def test_xbom_validation(xbom_file):
    """Test XBOM validation functionality"""
    logger = logging.getLogger(__name__)
    
    # Test validation command
    cmd = [
        "python3", "tools/xbom_static_scan.py",
        "--validate", str(xbom_file),
        "--verbose"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info("✓ XBOM validation successful")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"XBOM validation failed: {e}")
        logger.error(f"stderr: {e.stderr}")
        return False


def test_xbom_content(xbom_file):
    """Test XBOM content for expected elements"""
    logger = logging.getLogger(__name__)
    
    try:
        with open(xbom_file) as f:
            xbom_data = json.load(f)
            
        # Check required fields
        required_fields = ["metadata", "imports", "dataset_paths", "config_files", 
                          "environment_vars", "seeds", "entrypoint", "signature"]
        
        for field in required_fields:
            if field not in xbom_data:
                logger.error(f"Missing required field: {field}")
                return False
                
        logger.info("✓ All required XBOM fields present")
        
        # Check metadata content
        metadata = xbom_data["metadata"]
        if not metadata.get("script_sha256"):
            logger.error("Missing script SHA256")
            return False
            
        logger.info("✓ XBOM metadata complete")
        
        # Check imports - should have multiple ML libraries
        imports = xbom_data["imports"]
        import_modules = [imp["module"] for imp in imports]
        
        expected_imports = ["numpy", "pandas", "torch", "sklearn"]
        found_imports = [mod for mod in expected_imports if any(mod in imp for imp in import_modules)]
        
        if len(found_imports) < 2:  # Should find at least 2 ML libraries
            logger.warning(f"Expected more ML imports, found: {found_imports}")
        else:
            logger.info(f"✓ Found expected imports: {found_imports}")
            
        # Check environment variables
        env_vars = xbom_data["environment_vars"]
        if len(env_vars) > 0:
            logger.info(f"✓ Found {len(env_vars)} environment variable references")
        else:
            logger.warning("No environment variables detected")
            
        # Check seeds
        seeds = xbom_data["seeds"]
        if len(seeds) > 0:
            logger.info(f"✓ Found {len(seeds)} seed declarations")
        else:
            logger.warning("No seed declarations detected")
            
        # Check signature
        if xbom_data.get("signature"):
            logger.info("✓ XBOM is cryptographically signed")
        else:
            logger.error("XBOM signature missing")
            return False
            
        logger.info("✓ XBOM content validation passed")
        return True
        
    except Exception as e:
        logger.error(f"Failed to validate XBOM content: {e}")
        return False


def test_batch_scanning():
    """Test batch scanning of experiments directory"""
    logger = logging.getLogger(__name__)
    
    experiments_dir = Path("experiments")
    if not experiments_dir.exists():
        logger.error("Experiments directory not found")
        return False
        
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "batch_output"
        
        cmd = [
            "python3", "tools/xbom_static_scan.py",
            "--experiments-dir", str(experiments_dir),
            "--output-dir", str(output_path),
            "--verbose"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info("✓ Batch scanning successful")
            
            # Check output files
            xbom_files = list(output_path.glob("*.json"))
            if len(xbom_files) >= 1:
                logger.info(f"✓ Generated {len(xbom_files)} XBOM files")
                return True
            else:
                logger.error("No XBOM files generated in batch mode")
                return False
                
        except subprocess.CalledProcessError as e:
            logger.error(f"Batch scanning failed: {e}")
            logger.error(f"stderr: {e.stderr}")
            return False


def test_schema_compliance():
    """Test XBOM schema compliance"""
    logger = logging.getLogger(__name__)
    
    schema_file = Path("spec/xbom_schema.json")
    if not schema_file.exists():
        logger.error("XBOM schema file not found")
        return False
        
    try:
        with open(schema_file) as f:
            schema_data = json.load(f)
            
        # Basic schema validation
        if "$schema" not in schema_data:
            logger.error("Schema missing $schema field")
            return False
            
        if "properties" not in schema_data:
            logger.error("Schema missing properties field")
            return False
            
        logger.info("✓ XBOM schema file is valid JSON")
        
        # Check for key schema elements
        required_props = ["metadata", "imports", "dataset_paths", "signature"]
        properties = schema_data["properties"]
        
        for prop in required_props:
            if prop not in properties:
                logger.error(f"Schema missing property: {prop}")
                return False
                
        logger.info("✓ XBOM schema contains required properties")
        return True
        
    except Exception as e:
        logger.error(f"Schema validation failed: {e}")
        return False


def test_signing_key_generation():
    """Test signing key generation"""
    logger = logging.getLogger(__name__)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Test key generation by running scanner (will auto-create keys)
        experiment_path = Path("experiments/example_ml_experiment.py")
        output_path = Path(temp_dir) / "key_test_output"
        
        cmd = [
            "python3", "tools/xbom_static_scan.py",
            "--single-file", str(experiment_path),
            "--output-dir", str(output_path),
            "--repo-root", temp_dir,
            "--verbose"
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            
            # Check if keys were created
            key_file = Path(temp_dir) / "provenance" / "xbom_signing_key.pem"
            pub_key_file = Path(temp_dir) / "provenance" / "xbom_signing_key.pub"
            
            if key_file.exists() and pub_key_file.exists():
                logger.info("✓ Signing key pair generated successfully")
                return True
            else:
                logger.error("Signing key pair not generated")
                return False
                
        except subprocess.CalledProcessError as e:
            logger.error(f"Key generation test failed: {e}")
            return False


def main():
    """Run all XBOM system tests"""
    logger = setup_test_logging()
    
    logger.info("Starting XBOM system integration tests...")
    
    tests = [
        ("Scanner Installation", test_scanner_installation),
        ("Schema Compliance", test_schema_compliance),
        ("Signing Key Generation", test_signing_key_generation),
        ("Experiment Scanning", test_experiment_scanning),
        ("Batch Scanning", test_batch_scanning),
    ]
    
    results = {}
    xbom_file = None
    
    for test_name, test_func in tests:
        logger.info(f"\n--- Testing: {test_name} ---")
        try:
            result = test_func()
            results[test_name] = result
            
            # Special handling for experiment scanning to get XBOM file
            if test_name == "Experiment Scanning" and result:
                xbom_file = result
                
            if result is True:
                logger.info(f"✓ {test_name}: PASSED")
            else:
                logger.error(f"✗ {test_name}: FAILED")
                
        except Exception as e:
            logger.error(f"✗ {test_name}: ERROR - {e}")
            results[test_name] = False
    
    # Additional tests that depend on successful XBOM generation
    if xbom_file:
        logger.info(f"\n--- Testing: XBOM Validation ---")
        results["XBOM Validation"] = test_xbom_validation(xbom_file)
        
        logger.info(f"\n--- Testing: XBOM Content ---")
        results["XBOM Content"] = test_xbom_content(xbom_file)
    
    # Summary
    logger.info("\n" + "="*50)
    logger.info("XBOM SYSTEM TEST SUMMARY")
    logger.info("="*50)
    
    passed = sum(1 for result in results.values() if result is True)
    failed = len(results) - passed
    
    for test_name, result in results.items():
        status = "PASS" if result is True else "FAIL"
        logger.info(f"{test_name:<25} {status}")
    
    logger.info("-" * 50)
    logger.info(f"Total Tests: {len(results)}")
    logger.info(f"Passed: {passed}")
    logger.info(f"Failed: {failed}")
    
    if failed == 0:
        logger.info("\n🎉 ALL TESTS PASSED - XBOM system is working correctly!")
        sys.exit(0)
    else:
        logger.error(f"\n💥 {failed} TESTS FAILED - XBOM system needs attention")
        sys.exit(1)


if __name__ == "__main__":
    main()