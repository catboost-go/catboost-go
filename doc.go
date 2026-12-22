// Package catboost provides Go bindings for the CatBoost C API (libcatboostmodel).
//
// The shared library (libcatboostmodel.so on Linux, libcatboostmodel.dylib on macOS)
// is loaded dynamically via dlopen on first use, so packages importing catboost
// compile and pass static analysis even on machines without the shared library installed.
//
// Inference methods on a loaded [Model] are safe for concurrent use by multiple
// goroutines. Mutating configuration calls such as [Model.SetPredictionType] and
// [Model.EnableGPU] are not concurrent-safe and must be called before sharing
// the model across goroutines.
package catboost
