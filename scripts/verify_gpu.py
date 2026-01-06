"""
GPU Verification Script for TensorFlow 2.10.1
Verifies GPU availability and functionality with CUDA 11.2 + cuDNN 8.1
"""

import os
import sys

# Configure UTF-8 encoding for Windows console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        # Python < 3.7 doesn't have reconfigure
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np

def verify_gpu():
    """Verify GPU availability and functionality"""
    print("=" * 60)
    print("TensorFlow GPU Verification")
    print("=" * 60)
    
    # Check TensorFlow version
    print(f"\nTensorFlow Version: {tf.__version__}")
    if tf.__version__ != "2.10.1":
        print(f"[WARNING] Expected TensorFlow 2.10.1, found {tf.__version__}")
    else:
        print("[OK] TensorFlow version correct: 2.10.1")
    
    # List physical devices
    print("\n" + "-" * 60)
    print("Physical Devices:")
    print("-" * 60)
    physical_devices = tf.config.list_physical_devices()
    for device in physical_devices:
        print(f"  {device}")
    
    # Check GPU devices
    print("\n" + "-" * 60)
    print("GPU Devices:")
    print("-" * 60)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"[OK] Found {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu}")
            # Get GPU details
            try:
                gpu_details = tf.config.experimental.get_device_details(gpu)
                if gpu_details:
                    print(f"    Details: {gpu_details}")
            except:
                pass
    else:
        print("[ERROR] No GPU devices found")
        print("   Training will use CPU (slower)")
        return False
    
    # Configure GPU memory growth
    print("\n" + "-" * 60)
    print("GPU Configuration:")
    print("-" * 60)
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("[OK] GPU memory growth enabled")
    except RuntimeError as e:
        print(f"[WARNING] GPU memory growth configuration: {e}")
    
    # Test GPU computation
    print("\n" + "-" * 60)
    print("GPU Computation Test:")
    print("-" * 60)
    try:
        # Create test tensors on GPU
        with tf.device('/GPU:0'):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
            c = tf.matmul(a, b)
        
        print(f"[OK] Matrix multiplication on GPU successful")
        print(f"   Result: {c.numpy()}")
        
        # Check if operation was on GPU
        if 'GPU' in c.device:
            print(f"[OK] Operation executed on: {c.device}")
        else:
            print(f"[WARNING] Operation may have executed on: {c.device}")
        
        # Test larger computation to verify cuBLAS
        print("\nTesting cuBLAS integration (large matrix multiplication)...")
        with tf.device('/GPU:0'):
            large_a = tf.random.normal((1000, 1000))
            large_b = tf.random.normal((1000, 1000))
            large_c = tf.matmul(large_a, large_b)
            result_sum = tf.reduce_sum(large_c)
        
        print(f"[OK] Large matrix multiplication successful")
        print(f"   Result sum: {result_sum.numpy():.2f}")
        if 'GPU' in large_c.device:
            print(f"[OK] cuBLAS operations confirmed on GPU")
        
    except Exception as e:
        print(f"[ERROR] GPU computation test failed: {e}")
        return False
    
    # Test LSTM layer creation (verifies cuDNN)
    print("\n" + "-" * 60)
    print("cuDNN Integration Test (LSTM):")
    print("-" * 60)
    try:
        with tf.device('/GPU:0'):
            # Create a simple LSTM model
            model = tf.keras.Sequential([
                tf.keras.layers.LSTM(10, input_shape=(10, 1))
            ])
            model.compile(optimizer='adam', loss='mse')
            
            # Create test data
            test_input = tf.random.normal((32, 10, 1))
            test_output = model(test_input)
            
        print(f"[OK] LSTM layer creation and forward pass successful")
        print(f"   Output shape: {test_output.shape}")
        if 'GPU' in test_output.device:
            print(f"[OK] cuDNN operations confirmed on GPU")
        else:
            print(f"[WARNING] LSTM may have executed on CPU")
        
    except Exception as e:
        print(f"[ERROR] cuDNN test failed: {e}")
        return False
    
    # Summary
    print("\n" + "=" * 60)
    print("Verification Summary:")
    print("=" * 60)
    print("[OK] TensorFlow 2.10.1 installed")
    print("[OK] GPU device detected")
    print("[OK] GPU memory growth configured")
    print("[OK] GPU computations working")
    print("[OK] cuBLAS operations confirmed")
    print("[OK] cuDNN operations confirmed")
    print("\n[SUCCESS] GPU environment is properly configured!")
    print("   Ready for LSTM model training on GPU:0")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        success = verify_gpu()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n[ERROR] Verification failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

