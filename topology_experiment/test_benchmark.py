"""Quick test to see if benchmark works."""
from benchmark_models import benchmark_model
import traceback

try:
    print("Testing distilgpt2...")
    result = benchmark_model('distilgpt2', layer_idx=3)
    print(f"Success! Model: {result['model']}")
    print(f"Transfer scores: {result.get('transfer_scores', {})}")
except Exception as e:
    print(f"Error: {e}")
    traceback.print_exc()
