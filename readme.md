# GoScore

GoScore provides reusable Go packages, examples and benchmarks for serving traditional machine learning models with low-latency inference.

Using [ONNX](https://github.com/onnx/onnx) and [ONNX Runtime](https://github.com/microsoft/onnxruntime), GoScore runs compatible trained models directly within Go applications without requiring a separate Python inference service.

The repository includes a credit card fraud detection example using logistic regression, with native Go, ONNX Runtime and Python implementations for comparison.

## Requirements

**For inference in Go:**

- Go and a CGO-compatible C compiler.
- An ONNX Runtime shared library matching your operating system, architecture and Go binding version. Download it from the [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases).
- A compatible `.onnx` model and its input/output contract, including feature order and class labels.

Set the path to your native library before running GoScore. For example, on macOS:

```sh
export ONNXRUNTIME_SHARED_LIBRARY_PATH=/path/to/libonnxruntime.dylib
```

On Linux, use the corresponding `.so` library. GoScore reads this environment variable when initialising the runtime.

**For training and model export only:**

- Python and the dependencies in `training/requirements.txt`.
- A training dataset, such as the ULB credit card fraud dataset for the included example.

Python is also required to reproduce the Python reference benchmarks, but is not required to serve an exported model.

## Example Usage

### 1. Train and export a model

Clone or fork this repository, then run the following from its root:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt
python training/train.py --data data/creditcard.csv --output models
```

The training script exports the fitted logistic regression model and preprocessing pipeline to ONNX, along with coefficients, preprocessing parameters and model metadata for the native Go implementation. It also produces reference predictions for correctness tests.

Bring your own compatible ONNX model to skip training entirely.

### 2. Run inference from the command line

```sh
go run ./cmd/predict \
  -model models/fraud.onnx \
  -input testdata/transaction.json
```

The command returns the predicted class and probabilities as JSON. The included input fixture uses the model's declared feature order.

This provides a reproducible entry point for both developers and AI agents to execute inference in Go without needing to implement model execution themselves.

### 3. Embed inference in a Go application

```go
// Import the inference package using your fork's module path.
import (
    "context"
    "github.com/<owner>/goscore/inference"
)

func scoreTransactions(ctx context.Context, transactions [][]float32) ([][]float32, error) {
    model, err := inference.Open("models/fraud.onnx")
    if err != nil {
        return nil, err
    }
    defer model.Close()

    results := make([][]float32, 0, len(transactions))
    for _, features := range transactions {
        probabilities, err := model.Predict(ctx, features)
        if err != nil {
            return nil, err
        }
        results = append(results, probabilities)
    }
    return results, nil
}
```

For the fraud example, `Predict` returns class probabilities in the order documented by the model metadata. In a long-running application, open the model once at startup, reuse it for predictions and close it at shutdown. The package validates feature shapes and types before inference and returns results owned by the caller.

The inference API does not depend on HTTP, databases, queues or any particular web framework. Applications can expose it through an HTTP or gRPC service, use it in an event consumer, or call it directly from existing business logic.

## Using GoScore as a starting point

Teams can fork the repository or integrate its inference package into existing services. The model lifecycle, input validation, execution and correctness tests provide a starting point for their own ML serving infrastructure.

Applications remain responsible for domain rules, model selection, decision thresholds, monitoring and deployment. Model-specific input/output adapters can be added as new workloads require them. The initial public API targets tabular classification, so other model types may require different tensor adapters.

## Running Tests

```sh
go test ./...
go test -race ./...
go test -run '^$' -bench . -benchmem ./...
```

The tests cover model loading, input validation, prediction parity with reference outputs, resource cleanup and concurrent inference. Model-backed tests require the compatible native runtime and model fixtures.

Benchmarks measure:

- Model loading and warm inference latency (p50, p95 and p99).
- Throughput under concurrency and different batch sizes.
- Go allocations, CPU usage and process memory (including native allocations).
- End-to-end request latency separately from model execution.

Go allocation benchmarks do not capture native allocations, so process-level resource measurements are collected separately. Comparisons use equivalent models, preprocessing, input data and hardware settings. Benchmark results are reported separately from model accuracy and numerical agreement.

## Dependencies and Credits

- [ONNX](https://github.com/onnx/onnx): the interoperable model format and operator specifications.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): Microsoft's native model execution engine.
- [onnxruntime_go](https://github.com/yalue/onnxruntime_go): Go bindings for ONNX Runtime.
- [scikit-learn](https://github.com/scikit-learn/scikit-learn): training and Python reference inference.
- [sklearn-onnx](https://github.com/onnx/sklearn-onnx): exporting supported scikit-learn models and pipelines to ONNX.

GoScore builds on these projects and focuses on their integration into Go applications, reproducible performance measurements and practical serving patterns.
