# catboost-go

[![Go Reference](https://pkg.go.dev/badge/github.com/catboost-go/catboost-go.svg)](https://pkg.go.dev/github.com/catboost-go/catboost-go)
[![CI](https://github.com/catboost-go/catboost-go/actions/workflows/ci.yml/badge.svg)](https://github.com/catboost-go/catboost-go/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Fast, concurrent-safe, zero-dependency Go bindings for the official CatBoost C API (`libcatboostmodel`).

## Motivation

Existing Go wrappers around CatBoost work well for offline scripts and basic inference, but high-throughput, latency-sensitive services — such as **search and recommendation ranking, real-time bidding, and fraud scoring** — typically run into FFI and GC bottlenecks on large batches: thousands of per-row `runtime.cgocall` transitions, repeated `C.CString` allocations on the C heap, rigid compile-time `-lcatboostmodel` linking, or violations of Go's strict CGO pointer passing rules.

`catboost-go` rethinks the Go ↔ `libcatboostmodel` boundary from scratch: it keeps ergonomic runtime `dlopen` loading and a familiar 2D slice API for quick integration, while adding a zero-allocation `PredictFlat` + `HashCatFeature` pipeline built for production workloads.

## Highlights

- **Zero external dependencies** in `go.mod` (standard library + CGO only).
- **Single CGO call per batch:** row pointer tables are assembled inside C on stack scratch buffers (for batches up to 256 documents) or a single contiguous allocation for larger batches, eliminating `(3 + 2*C)*N + 8` `runtime.cgocall` transitions and thousands of C `malloc`/`free` calls per request.
- **Zero-allocation hot path (`PredictFlat` + `HashCatFeature`):** pre-hash string or integer categorical features without `C.CString` and evaluate directly into caller-managed `[]float64` buffers (`0 B/op`, `0 allocs/op`).
- **Zero-copy model loading (`LoadFromMmap` & `LoadFromBufferZeroCopy`):** initialize models ~7x faster directly over read-only OS `mmap` pages or pinned byte buffers without duplicating tree arrays on the C++ heap (supported on `libcatboostmodel >= v1.2.9`, with graceful fallback awareness on `1.2.8`).
- **Strict CGO & thread safety:**
  - Verified under `GOEXPERIMENT=cgocheck2` and `go test -race` (no Go pointers stored in C heap).
  - Thread-local C++ exception messages (`GetErrorString()`) are captured immediately inside the failing C call on the same OS thread `M`, without fragile substring filters or `runtime.LockOSThread()` overhead.
  - All native arrays returned by metadata inspection (`FloatFeatureIndices`, `CatFeatureIndices`, `UsedFeatureNames`, `SupportedEvaluatorTypes`) are copied into Go memory before deterministic C deallocation.
  - `Model.Close()` coordinates with in-flight readers via `sync.RWMutex` to prevent use-after-free crashes.
- **Runtime `dlopen` loading:** services importing `catboost-go` compile, vet, and lint even on machines where `libcatboostmodel` is not installed.
- **Full C API coverage:** regression, binary & multiclass classification, ranking, `RawFormulaVal`, `Probability`, `MultiProbability`, `Class`, `Exponent`, `RMSEWithUncertainty`, staged tree evaluation `[treeStart, treeEnd)`, column-major transposed evaluation (`PredictFlatTransposed`), single-class multiclass evaluation (`PredictSpecificClass` / `PredictSpecificClassFlat`), text features, embedding features, model metadata, and GPU evaluation.

---

## Prerequisites: `libcatboostmodel`

Download the prebuilt shared library from the official [CatBoost Releases](https://github.com/catboost/catboost/releases):

```bash
# Linux (x86_64)
curl -fsSL https://github.com/catboost/catboost/releases/download/v1.2.10/libcatboostmodel-linux-x86_64-1.2.10.so \
  -o /usr/local/lib/libcatboostmodel.so

# Linux (aarch64)
curl -fsSL https://github.com/catboost/catboost/releases/download/v1.2.10/libcatboostmodel-linux-aarch64-1.2.10.so \
  -o /usr/local/lib/libcatboostmodel.so

# macOS (Universal2: Apple Silicon arm64 + Intel x86_64)
curl -fsSL https://github.com/catboost/catboost/releases/download/v1.2.10/libcatboostmodel-darwin-universal2-1.2.10.dylib \
  -o /usr/local/lib/libcatboostmodel.dylib

# Note: if you downloaded the macOS .dylib via a web browser instead of curl,
# clear the Gatekeeper quarantine attribute before loading:
# xattr -d com.apple.quarantine /usr/local/lib/libcatboostmodel.dylib
```

### Library Resolution Order

On first use (or via explicit `catboost.Init(path)`), the shared library is resolved in the following order:

1. Explicit path passed to `catboost.Init(path)` (or `catboost.SetSharedLibraryPath(path)`).
2. `CATBOOST_LIBRARY_PATH` environment variable.
3. System dynamic linker search (`libcatboostmodel.so` / `libcatboostmodel.dylib`, honoring `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`) followed by `/usr/local/lib`, `/opt/homebrew/lib` (macOS), and `/usr/lib` (Linux).

---

## Installation

```bash
go get github.com/catboost-go/catboost-go
```

---

## Usage

### 1. High-Level API (`Predict`)

Convenient 2D slice API supporting numerical, categorical, text, and embedding features — still executed in **1 CGO call** per batch with internal scratch buffer pooling:

```go
package main

import (
	"fmt"
	"log"

	catboost "github.com/catboost-go/catboost-go"
)

func main() {
	model, err := catboost.LoadFromFile("model.cbm")
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	if err := model.SetPredictionType(catboost.Probability); err != nil {
		log.Fatal(err)
	}

	floats := [][]float32{
		{0.75, 12.0, -0.5},
		{-1.1, 4.2, 0.9},
	}
	cats := [][]string{
		{"eu", "pro"},
		{"us", "free"},
	}

	scores, err := model.Predict(floats, cats)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(scores)
}
```

### 2. High-Throughput Zero-Allocation API (`PredictFlat` + `HashCatFeature`)

For low-latency ranking and scoring services, pack row-major features into reusable contiguous slices (for example from a `sync.Pool`) and pre-hash categorical values:

```go
// Precompute or cache 32-bit CatBoost categorical hashes (zero allocations, no C.CString):
regionHash := catboost.HashCatFeature("eu")
tierHash := catboost.HashCatFeature("pro")

const nDocs = 2
// Contiguous row-major float features: nDocs * model.FloatFeaturesCount()
flatFloats := []float32{
	0.75, 12.0, -0.5,
	-1.1, 4.2, 0.9,
}
// Contiguous row-major categorical hashes: nDocs * model.CatFeaturesCount() (nil if CatFeaturesCount() == 0)
flatCatHashes := []int32{
	regionHash, tierHash,
	regionHash, catboost.HashCatFeature("free"),
}

// Reusable destination slice: len(dst) >= nDocs * model.PredictionDimensionsCount()
dst := make([]float64, nDocs*model.PredictionDimensionsCount())

// 1 CGO call, 0 Go heap allocations, 0 C string allocations:
if err := model.PredictFlat(nDocs, flatFloats, flatCatHashes, dst); err != nil {
	log.Fatal(err)
}
```

### 3. Zero-Copy Model Loading (`LoadFromMmap` & `LoadFromBufferZeroCopy`)

On `libcatboostmodel >= v1.2.9` (`catboost.SupportsZeroCopy() == true`), large `.cbm` models can be initialized directly over read-only memory-mapped files or pinned buffers without duplicating tree structures on the C++ heap:

```go
// Memory-mapped file (released automatically via munmap on Close):
model, err := catboost.LoadFromMmap("large_model.cbm")
if err != nil {
	log.Fatal(err)
}
defer model.Close()
```

---

## Benchmarks vs `mirecl/catboost-cgo` (`v0.9.0`)

Environment: **Apple M4 Pro (`darwin/arm64`), Go 1.27, CatBoost `libcatboostmodel` v1.2.8**.  
Models: synthetic regressors with **64 float features, 100 oblivious trees (depth 6)** — without and with a string categorical feature. Both libraries are verified bit-for-bit identical (`TestBitExactParityWithMirecl`).

> Note: `go test -benchmem` only tracks Go heap allocations. Under the hood on a `4,000`-document batch with 1 categorical feature, `mirecl/catboost-cgo` performs `~20,008` `runtime.cgocall` transitions and `~8,002` unmanaged C `malloc`/`calloc` + `free` pairs before tree evaluation starts. `catboost-go` performs **1 `cgocall`**.

### 64 Float + 1 Categorical Feature (100 trees, depth 6)

| Batch (`docs`) | `mirecl` `Predict` | `catboost-go` `Predict` (`[][]string`) | `catboost-go` `PredictFlat` (`0 allocs/op`) | Speedup (`PredictFlat`) |
|---:|---:|---:|---:|---:|
| `1` | `1.21 µs` (`1 alloc`) | `0.94 µs` (`1 alloc`) | **`0.87 µs` (`0 B/op`, `0 allocs`)** | **1.39x** |
| `150` | `36.1 µs` (`1 alloc`) | `20.4 µs` (`1 alloc`) | **`19.0 µs` (`0 B/op`, `0 allocs`)** | **1.90x** |
| `1,000` | `228.7 µs` (`1 alloc`) | `121.5 µs` (`1 alloc`) | **`113.9 µs` (`0 B/op`, `0 allocs`)** | **2.01x** |
| `4,000` | `909.0 µs` (`1 alloc`) | `475.2 µs` (`1 alloc`) | **`435.3 µs` (`0 allocs`)** | **2.09x** |

### 64 Float Features, 0 Categorical Features (100 trees, depth 6)

| Batch (`docs`) | `mirecl` `Predict` | `catboost-go` `Predict` (`[][]float32`) | `catboost-go` `PredictFlat` (`0 allocs/op`) | Speedup (`PredictFlat`) |
|---:|---:|---:|---:|---:|
| `1` | `0.94 µs` (`1 alloc`) | `0.71 µs` (`1 alloc`) | **`0.67 µs` (`0 B/op`, `0 allocs`)** | **1.40x** |
| `150` | `27.5 µs` (`1 alloc`) | `18.8 µs` (`1 alloc`) | **`18.7 µs` (`0 B/op`, `0 allocs`)** | **1.47x** |
| `1,000` | `168.7 µs` (`1 alloc`) | `111.2 µs` (`1 alloc`) | **`109.4 µs` (`0 B/op`, `0 allocs`)** | **1.54x** |
| `4,000` | `683.9 µs` (`1 alloc`) | `438.3 µs` (`1 alloc`) | **`417.5 µs` (`0 allocs`)** | **1.64x** |

Reproduce locally from the isolated benchmark submodule (kept separate so the root module stays dependency-free):

```bash
cd benchmarks
go test -v ./...
go test -bench=. -benchmem ./...
```

---

## Concurrency & Testing

- All inference (`Predict*`, `PredictFlat*`) and metadata inspection methods on a loaded `*Model` are **safe for concurrent use** across goroutines.
- Configuration methods (`SetPredictionType`, `SetPredictionTypeString`, `EnableGPU`) acquire an exclusive lock on the `Model` and are best called once right after loading.
- Run the full test and strict CGO pointer validation suite:

```bash
GOEXPERIMENT=cgocheck2 go test -race -v ./...
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
