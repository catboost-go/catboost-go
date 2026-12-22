//go:build cgo && (linux || darwin)

package catboost

/*
#include <stdlib.h>
#include "bridge.h"
*/
import "C"

import (
	"math"
	"runtime"
	"unsafe"
)

// Common metadata keys stored inside trained CatBoost models.
const (
	MetaVersionInfo     = "catboost_version_info"
	MetaModelGUID       = "model_guid"
	MetaParams          = "params"
	MetaTrainFinishTime = "train_finish_time"
	MetaTraining        = "training"
	MetaOutputOptions   = "output_options"
)

// FloatFeaturesCount returns the number of numerical float features expected by the model.
// This value is cached at load time and performs zero CGO calls.
func (m *Model) FloatFeaturesCount() int {
	return m.floatCount
}

// CatFeaturesCount returns the number of categorical features expected by the model.
// This value is cached at load time and performs zero CGO calls.
func (m *Model) CatFeaturesCount() int {
	return m.catCount
}

// TextFeaturesCount returns the number of text features expected by the model.
// This value is cached at load time and performs zero CGO calls.
func (m *Model) TextFeaturesCount() int {
	return m.textCount
}

// EmbeddingFeaturesCount returns the number of embedding features expected by the model.
// This value is cached at load time and performs zero CGO calls.
func (m *Model) EmbeddingFeaturesCount() int {
	return m.embeddingCount
}

// FeaturesCount returns the total number of expected features across all feature types
// (float + categorical + text + embedding).
func (m *Model) FeaturesCount() int {
	return m.floatCount + m.catCount + m.textCount + m.embeddingCount
}

// TreeCount returns the total number of trees in the loaded model.
// This value is cached at load time and performs zero CGO calls.
func (m *Model) TreeCount() int {
	return m.treeCount
}

// DimensionsCount returns the raw approximation dimension of the model
// (1 for regression and binary classification, K for K-class classification).
// This value is cached at load time and performs zero CGO calls.
func (m *Model) DimensionsCount() int {
	return m.dimensions
}

// PredictionDimensionsCount returns the number of output float64 values produced per document
// for the currently configured [PredictionType] (for example, 2 for [RMSEWithUncertainty]).
func (m *Model) PredictionDimensionsCount() int {
	m.mu.RLock()
	d := m.predictionDims
	m.mu.RUnlock()
	return d
}

// FloatFeatureIndices returns the flat dataset column indices of float features used by the model.
func (m *Model) FloatFeatureIndices() ([]int, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}
	if m.floatCount == 0 {
		return []int{}, nil
	}

	var cIndices *C.size_t
	var cCount C.size_t
	var errBuf [cErrBufSize]C.char

	if !C.cb_get_float_feature_indices(m.handle, &cIndices, &cCount, &errBuf[0], C.size_t(len(errBuf))) {
		return nil, wrapCErr(ErrMetadata, C.GoString(&errBuf[0]))
	}
	return copyAndFreeSizeTSlice(cIndices, cCount), nil
}

// CatFeatureIndices returns the flat dataset column indices of categorical features used by the model.
func (m *Model) CatFeatureIndices() ([]int, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}
	if m.catCount == 0 {
		return []int{}, nil
	}

	var cIndices *C.size_t
	var cCount C.size_t
	var errBuf [cErrBufSize]C.char

	if !C.cb_get_cat_feature_indices(m.handle, &cIndices, &cCount, &errBuf[0], C.size_t(len(errBuf))) {
		return nil, wrapCErr(ErrMetadata, C.GoString(&errBuf[0]))
	}
	return copyAndFreeSizeTSlice(cIndices, cCount), nil
}

// TextFeatureIndices returns the flat dataset column indices of text features used by the model.
func (m *Model) TextFeatureIndices() ([]int, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}
	if m.textCount == 0 {
		return []int{}, nil
	}

	var cIndices *C.size_t
	var cCount C.size_t
	var errBuf [cErrBufSize]C.char

	if !C.cb_get_text_feature_indices(m.handle, &cIndices, &cCount, &errBuf[0], C.size_t(len(errBuf))) {
		return nil, wrapCErr(ErrMetadata, C.GoString(&errBuf[0]))
	}
	return copyAndFreeSizeTSlice(cIndices, cCount), nil
}

// EmbeddingFeatureIndices returns the flat dataset column indices of embedding features used by the model.
func (m *Model) EmbeddingFeatureIndices() ([]int, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}
	if m.embeddingCount == 0 {
		return []int{}, nil
	}

	var cIndices *C.size_t
	var cCount C.size_t
	var unsupported C.int
	var errBuf [cErrBufSize]C.char

	if !C.cb_get_embedding_feature_indices(m.handle, &cIndices, &cCount, &unsupported, &errBuf[0], C.size_t(len(errBuf))) {
		if unsupported != 0 {
			return nil, wrapCErr(ErrSymbolNotAvailable, C.GoString(&errBuf[0]))
		}
		return nil, wrapCErr(ErrMetadata, C.GoString(&errBuf[0]))
	}
	return copyAndFreeSizeTSlice(cIndices, cCount), nil
}

func copyAndFreeSizeTSlice(cIndices *C.size_t, cCount C.size_t) []int {
	if cIndices == nil {
		return []int{}
	}
	defer C.free(unsafe.Pointer(cIndices))

	n := int(cCount)
	if n == 0 {
		return []int{}
	}
	raw := unsafe.Slice(cIndices, n)
	out := make([]int, n)
	for i, v := range raw {
		out[i] = int(v)
	}
	return out
}

// UsedFeatureNames returns the names of features stored in the model, in model order.
// Both the returned C strings and the C pointer array are freed before returning.
func (m *Model) UsedFeatureNames() ([]string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}

	var cNames **C.char
	var cCount C.size_t
	var errBuf [cErrBufSize]C.char

	if !C.cb_get_used_feature_names(m.handle, &cNames, &cCount, &errBuf[0], C.size_t(len(errBuf))) {
		return nil, wrapCErr(ErrMetadata, C.GoString(&errBuf[0]))
	}
	if cNames == nil {
		return []string{}, nil
	}
	defer C.cb_free_feature_names(cNames, cCount)

	n := int(cCount)
	if n == 0 {
		return []string{}, nil
	}
	raw := unsafe.Slice(cNames, n)
	out := make([]string, n)
	for i, s := range raw {
		if s != nil {
			out[i] = C.GoString(s)
		}
	}
	return out, nil
}

// HasMetadataKey reports whether the model metadata dictionary contains key.
// Returns false if the model is closed.
func (m *Model) HasMetadataKey(key string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return false
	}

	var keyPtr *C.char
	if len(key) > 0 {
		keyPtr = (*C.char)(unsafe.Pointer(unsafe.StringData(key)))
	}
	ok := bool(C.cb_has_metadata_key(m.handle, keyPtr, C.size_t(len(key))))
	runtime.KeepAlive(key)
	return ok
}

// LookupInfoValue returns the metadata value associated with key and true if the key exists.
// Returns ("", false) if the key is absent or if the model is closed.
func (m *Model) LookupInfoValue(key string) (string, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return "", false
	}

	var keyPtr *C.char
	if len(key) > 0 {
		keyPtr = (*C.char)(unsafe.Pointer(unsafe.StringData(key)))
	}

	var valPtr *C.char
	var valLen C.size_t
	ok := bool(C.cb_lookup_info_value(m.handle, keyPtr, C.size_t(len(key)), &valPtr, &valLen))
	runtime.KeepAlive(key)
	if !ok || valPtr == nil || uint64(valLen) > math.MaxInt32 {
		return "", false
	}
	return C.GoStringN(valPtr, C.int(valLen)), true
}

// InfoValue returns the metadata string for key, or "" if the key is not present.
func (m *Model) InfoValue(key string) string {
	v, _ := m.LookupInfoValue(key)
	return v
}
