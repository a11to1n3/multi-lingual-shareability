#!/bin/bash
# Quick progress monitor for the benchmark

echo "=== Benchmark Progress Monitor ==="
echo ""

# Check if process is running
if pgrep -f "benchmark_models.py" > /dev/null; then
    echo "✅ Benchmark is RUNNING"
    ps aux | grep "benchmark_models.py" | grep -v grep | awk '{hours=int($10/60); mins=$10%60; print "   Runtime: "hours"h "mins"m | CPU: "$3"% | Memory: "$4"%"}'
else
    echo "❌ Benchmark is NOT running"
fi

echo ""
echo "=== Completed Models ==="
cd "$(dirname "$0")"
if [ -f "results/model_benchmark.csv" ]; then
    TOTAL=$(wc -l < results/model_benchmark.csv | tr -d ' ')
    COMPLETED=$((TOTAL - 1))  # Subtract header
    echo "Completed: $COMPLETED/52 models ($(echo "scale=1; $COMPLETED*100/52" | bc)%)"
    echo ""
    echo "Last 5 completed:"
    tail -5 results/model_benchmark.csv | awk -F',' '{printf "  %-40s Acc: %s  Transfer: %s\n", $1, $5, $6}'
else
    echo "No results file yet"
fi

echo ""
echo "=== Current Activity ==="
if [ -f "benchmark_all_models.log" ]; then
    echo "Recent log activity:"
    tail -3 benchmark_all_models.log | grep -E "Layer [0-9]+:|Benchmarking:|Model has" | tail -3
    echo ""
    echo "Last update: $(stat -c '%y' benchmark_all_models.log | cut -d'.' -f1)"
else
    echo "No log file found"
fi

echo ""
echo "=== GPU Status ==="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | awk -F',' '{printf "GPU Memory: %s / %s (%.1f%%) | Utilization: %s\n", $1, $2, ($1/$2)*100, $3}' || echo "GPU info not available"
