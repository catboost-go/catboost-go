//go:build cgo && (linux || darwin)

package catboost

/*
#include <stdlib.h>
#include "bridge.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// PredictionType specifies the output transformation applied by CatBoost during inference.
type PredictionType int

const (
	RawFormulaVal       PredictionType = C.APT_RAW_FORMULA_VAL
	Exponent            PredictionType = C.APT_EXPONENT
	RMSEWithUncertainty PredictionType = C.APT_RMSE_WITH_UNCERTAINTY
	Probability         PredictionType = C.APT_PROBABILITY
	Class               PredictionType = C.APT_CLASS
	MultiProbability    PredictionType = C.APT_MULTI_PROBABILITY
)

// String returns the canonical CatBoost name of the prediction type.
func (p PredictionType) String() string {
	switch p {
	case RawFormulaVal:
		return "RawFormulaVal"
	case Exponent:
		return "Exponent"
	case RMSEWithUncertainty:
		return "RMSEWithUncertainty"
	case Probability:
		return "Probability"
	case Class:
		return "Class"
	case MultiProbability:
		return "MultiProbability"
	default:
		return fmt.Sprintf("PredictionType(%d)", int(p))
	}
}

// EvaluatorType identifies a formula evaluation device supported by a loaded model.
type EvaluatorType int

const (
	EvaluatorCPU EvaluatorType = C.CBA_FET_CPU
	EvaluatorGPU EvaluatorType = C.CBA_FET_GPU
)

func (e EvaluatorType) String() string {
	switch e {
	case EvaluatorCPU:
		return "CPU"
	case EvaluatorGPU:
		return "GPU"
	default:
		return fmt.Sprintf("EvaluatorType(%d)", int(e))
	}
}

// Model wraps a native CatBoost ModelCalcerHandle.
//
// Read-only inference and metadata methods on Model are safe for concurrent use
// by multiple goroutines. Call [Model.Close] when the model is no longer needed
// to release native C++ memory immediately.
type Model struct {
	mu     sync.RWMutex
	handle unsafe.Pointer

	floatCount     int
	catCount       int
	textCount      int
	embeddingCount int
	treeCount      int
	dimensions     int
	predictionDims int
	predictionType PredictionType
}

// LoadFromBuffer parses a binary CatBoost model (.cbm) from an in-memory byte slice.
// The slice is only read during LoadFromBuffer and does not need to be retained afterwards.
func LoadFromBuffer(data []byte) (*Model, error) {
	if len(data) == 0 {
		return nil, ErrEmptyModelBuffer
	}
	if err := ensureLoaded(); err != nil {
		return nil, err
	}

	var meta C.cb_model_meta
	var errBuf [cErrBufSize]C.char

	h := C.cb_model_load_buffer(
		unsafe.Pointer(unsafe.SliceData(data)),
		C.size_t(len(data)),
		&meta,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	runtime.KeepAlive(data)

	if h == nil {
		return nil, wrapCErr(ErrLoadModel, C.GoString(&errBuf[0]))
	}
	return newModel(h, &meta), nil
}

// LoadFromFile loads a binary CatBoost model (.cbm) directly from disk via the native C++ loader,
// avoiding an extra copy of the model file on the Go heap.
func LoadFromFile(filename string) (*Model, error) {
	if err := ensureLoaded(); err != nil {
		return nil, err
	}

	cFilename := C.CString(filename)
	defer C.free(unsafe.Pointer(cFilename))

	var meta C.cb_model_meta
	var errBuf [cErrBufSize]C.char

	h := C.cb_model_load_file(
		cFilename,
		&meta,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if h == nil {
		return nil, wrapCErr(ErrLoadModel, C.GoString(&errBuf[0]))
	}
	return newModel(h, &meta), nil
}

func newModel(h unsafe.Pointer, meta *C.cb_model_meta) *Model {
	predDims := int(meta.prediction_dimensions_count)
	if predDims <= 0 {
		predDims = int(meta.dimensions_count)
	}
	if predDims <= 0 {
		predDims = 1
	}

	m := &Model{
		handle:         h,
		floatCount:     int(meta.float_features_count),
		catCount:       int(meta.cat_features_count),
		textCount:      int(meta.text_features_count),
		embeddingCount: int(meta.embedding_features_count),
		treeCount:      int(meta.tree_count),
		dimensions:     int(meta.dimensions_count),
		predictionDims: predDims,
		predictionType: RawFormulaVal,
	}
	runtime.SetFinalizer(m, (*Model).Close)
	return m
}

// Close releases the underlying native CatBoost model handle.
// Close is idempotent and waits for any in-flight predictions to finish before freeing C++ memory.
func (m *Model) Close() error {
	m.mu.Lock()
	h := m.handle
	m.handle = nil
	m.mu.Unlock()

	if h != nil {
		runtime.SetFinalizer(m, nil)
		C.cb_model_delete(h)
	}
	return nil
}

// SetPredictionType configures the output transformation used by subsequent predictions.
func (m *Model) SetPredictionType(pt PredictionType) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.handle == nil {
		return ErrModelClosed
	}

	errBuf := getErrBuf()
	res := C.cb_set_prediction_type(m.handle, C.int(pt), &errBuf[0], C.size_t(cErrBufSize))
	if res.ok == 0 {
		msg := C.GoString(&errBuf[0])
		putErrBuf(errBuf)
		return wrapCErr(ErrSetPredictionType, msg)
	}
	putErrBuf(errBuf)

	m.predictionType = pt
	if res.dims > 0 {
		m.predictionDims = int(res.dims)
	}
	return nil
}

// SetPredictionTypeString configures the prediction type by its CatBoost string name
// (for example, "RawFormulaVal", "Probability", "Class", "MultiProbability").
func (m *Model) SetPredictionTypeString(name string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.handle == nil {
		return ErrModelClosed
	}

	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))

	errBuf := getErrBuf()
	res := C.cb_set_prediction_type_string(m.handle, cName, &errBuf[0], C.size_t(cErrBufSize))
	if res.ok == 0 {
		msg := C.GoString(&errBuf[0])
		putErrBuf(errBuf)
		return wrapCErr(ErrSetPredictionType, msg)
	}
	putErrBuf(errBuf)

	if pt, ok := parsePredictionTypeName(name); ok {
		m.predictionType = pt
	}
	if res.dims > 0 {
		m.predictionDims = int(res.dims)
	}
	return nil
}

func parsePredictionTypeName(name string) (PredictionType, bool) {
	switch name {
	case "RawFormulaVal":
		return RawFormulaVal, true
	case "Exponent":
		return Exponent, true
	case "RMSEWithUncertainty":
		return RMSEWithUncertainty, true
	case "Probability":
		return Probability, true
	case "Class":
		return Class, true
	case "MultiProbability":
		return MultiProbability, true
	default:
		return 0, false
	}
}

// PredictionType returns the currently configured prediction type.
func (m *Model) PredictionType() PredictionType {
	m.mu.RLock()
	pt := m.predictionType
	m.mu.RUnlock()
	return pt
}

// SupportedEvaluatorTypes returns the evaluation devices (CPU, GPU) supported by the loaded model.
func (m *Model) SupportedEvaluatorTypes() ([]EvaluatorType, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}

	var cTypes *C.int
	var cCount C.size_t
	var errBuf [cErrBufSize]C.char

	if !C.cb_get_supported_evaluators(m.handle, &cTypes, &cCount, &errBuf[0], C.size_t(len(errBuf))) {
		return nil, wrapCErr(ErrMetadata, C.GoString(&errBuf[0]))
	}
	if cTypes != nil {
		defer C.free(unsafe.Pointer(cTypes))
	}

	n := int(cCount)
	if n == 0 || cTypes == nil {
		return []EvaluatorType{}, nil
	}
	raw := unsafe.Slice(cTypes, n)
	out := make([]EvaluatorType, n)
	for i, v := range raw {
		out[i] = EvaluatorType(v)
	}
	return out, nil
}

// EnableGPU switches model evaluation onto the specified CUDA device ID (typically 0).
func (m *Model) EnableGPU(deviceID int) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.handle == nil {
		return ErrModelClosed
	}

	var errBuf [cErrBufSize]C.char
	if !C.cb_enable_gpu(m.handle, C.int(deviceID), &errBuf[0], C.size_t(len(errBuf))) {
		return wrapCErr(ErrEnableGPU, C.GoString(&errBuf[0]))
	}
	return nil
}
