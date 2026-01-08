"""
Test script for Celest-A Exoplanet Classification API

Usage:
    python api/test_api.py
"""

import requests
import json
import os
import sys

# API URL - environment variable'dan veya default local
API_BASE_URL = os.environ.get('API_URL', 'http://localhost:5000')

# Komut satırından URL al
if len(sys.argv) > 1:
    API_BASE_URL = sys.argv[1]

def test_health():
    """Test health check endpoint"""
    print("\n" + "="*60)
    print("Testing Health Check Endpoint")
    print("="*60)
    
    response = requests.get(f"{API_BASE_URL}/api/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_models_info():
    """Test models info endpoint"""
    print("\n" + "="*60)
    print("Testing Models Info Endpoint")
    print("="*60)
    
    response = requests.get(f"{API_BASE_URL}/api/models/info")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_single_prediction():
    """Test single prediction endpoint"""
    print("\n" + "="*60)
    print("Testing Single Prediction Endpoint")
    print("="*60)
    
    # Example exoplanet data
    test_data = {
        "Orbital Period": 10.5,
        "Transit Duration": 2.3,
        "Transit Depth": 500.0,
        "Planet Radius": 2.5,
        "Star Eff. Temp": 5500.0,
        "Stellar log": 4.5,
        "Star Radius": 1.0
    }
    
    print(f"Input Data:")
    print(json.dumps(test_data, indent=2))
    
    response = requests.post(
        f"{API_BASE_URL}/api/predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"\nStatus Code: {response.status_code}")
    print(f"Response:")
    print(json.dumps(response.json(), indent=2))
    return response.status_code == 200

def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\n" + "="*60)
    print("Testing Batch Prediction Endpoint")
    print("="*60)
    
    # Example batch data
    test_data = {
        "data": [
            {
                "Orbital Period": 10.5,
                "Transit Duration": 2.3,
                "Transit Depth": 500.0,
                "Planet Radius": 2.5,
                "Star Eff. Temp": 5500.0,
                "Stellar log": 4.5,
                "Star Radius": 1.0
            },
            {
                "Orbital Period": 15.2,
                "Transit Duration": 3.1,
                "Transit Depth": 300.0,
                "Planet Radius": 1.8,
                "Star Eff. Temp": 6000.0,
                "Stellar log": 4.3,
                "Star Radius": 1.2
            }
        ]
    }
    
    print(f"Input Data (2 samples):")
    print(json.dumps(test_data, indent=2))
    
    response = requests.post(
        f"{API_BASE_URL}/api/predict/batch",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"\nStatus Code: {response.status_code}")
    print(f"Response:")
    response_json = response.json()
    print(f"Count: {response_json.get('count', 0)}")
    print(f"First Prediction:")
    print(json.dumps(response_json.get('predictions', [{}])[0], indent=2))
    return response.status_code == 200

def test_error_handling():
    """Test error handling"""
    print("\n" + "="*60)
    print("Testing Error Handling")
    print("="*60)
    
    # Test with missing features
    incomplete_data = {
        "Orbital Period": 10.5,
        "Transit Duration": 2.3
        # Missing other features
    }
    
    response = requests.post(
        f"{API_BASE_URL}/api/predict",
        json=incomplete_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 400

def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("Celest-A API Test Suite")
    print("="*60)
    print("\nMake sure the API server is running on http://localhost:5000")
    print("Start the server with: python api/index.py")
    
    try:
        results = []
        
        results.append(("Health Check", test_health()))
        results.append(("Models Info", test_models_info()))
        results.append(("Single Prediction", test_single_prediction()))
        results.append(("Batch Prediction", test_batch_prediction()))
        results.append(("Error Handling", test_error_handling()))
        
        print("\n" + "="*60)
        print("Test Results Summary")
        print("="*60)
        for test_name, passed in results:
            status = "✓ PASSED" if passed else "✗ FAILED"
            print(f"{test_name}: {status}")
        
        all_passed = all(result[1] for result in results)
        print("\n" + "="*60)
        if all_passed:
            print("All tests PASSED! ✓")
        else:
            print("Some tests FAILED! ✗")
        print("="*60)
        
    except requests.exceptions.ConnectionError:
        print("\n✗ ERROR: Could not connect to API server.")
        print("Please make sure the server is running:")
        print("  python api/index.py")
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

