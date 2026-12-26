//go:build cgo && (linux || darwin)

package catboost

/*
#include <stdlib.h>
#include "bridge.h"
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"syscall"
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

	mmapData  []byte
	pinnedBuf []byte
	pinner    *runtime.Pinner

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

// LoadFromBufferZeroCopy initializes a Model directly over data without copying tree weights
// into separate C++ heap buffers (requires libcatboostmodel >= v1.2.9; returns [ErrSymbolNotAvailable]
// on older shared libraries).
//
// The backing memory of data is automatically pinned via [runtime.Pinner] until [Model.Close] returns.
// Callers must treat data as immutable while the Model remains open.
func LoadFromBufferZeroCopy(data []byte) (*Model, error) {
	if len(data) == 0 {
		return nil, ErrEmptyModelBuffer
	}
	if err := ensureLoaded(); err != nil {
		return nil, err
	}
	if !C.cb_supports_zero_copy() {
		return nil, wrapCErr(ErrSymbolNotAvailable, "LoadFullModelZeroCopy requires libcatboostmodel >= v1.2.9")
	}

	pinner := new(runtime.Pinner)
	rawPtr := unsafe.Pointer(unsafe.SliceData(data))
	pinner.Pin(unsafe.SliceData(data))

	var meta C.cb_model_meta
	var unsupported C.int
	var errBuf [cErrBufSize]C.char

	h := C.cb_model_load_zero_copy(
		rawPtr,
		C.size_t(len(data)),
		&meta,
		&unsupported,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if h == nil {
		pinner.Unpin()
		if unsupported != 0 {
			return nil, wrapCErr(ErrSymbolNotAvailable, C.GoString(&errBuf[0]))
		}
		return nil, wrapCErr(ErrLoadModel, C.GoString(&errBuf[0]))
	}

	m := newModel(h, &meta)
	m.pinnedBuf = data
	m.pinner = pinner
	return m, nil
}

// LoadFromMmap memory-maps filename read-only via syscall.Mmap and initializes a Model
// directly over the OS page cache via LoadFullModelZeroCopy (requires libcatboostmodel >= v1.2.9;
// returns [ErrSymbolNotAvailable] on older shared libraries).
//
// The memory mapping is automatically released via syscall.Munmap when [Model.Close] is called.
func LoadFromMmap(filename string) (*Model, error) {
	if err := ensureLoaded(); err != nil {
		return nil, err
	}
	if !C.cb_supports_zero_copy() {
		return nil, wrapCErr(ErrSymbolNotAvailable, "LoadFullModelZeroCopy requires libcatboostmodel >= v1.2.9")
	}

	f, err := os.Open(filename)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrLoadModel, err)
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrLoadModel, err)
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: %q is not a regular file", ErrLoadModel, filename)
	}
	size := st.Size()
	if size == 0 {
		return nil, ErrEmptyModelBuffer
	}
	if size > int64(math.MaxInt) {
		return nil, fmt.Errorf("%w: file size %d overflows int", ErrLoadModel, size)
	}

	mapped, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("%w: mmap %q: %w", ErrLoadModel, filename, err)
	}

	var meta C.cb_model_meta
	var unsupported C.int
	var errBuf [cErrBufSize]C.char

	h := C.cb_model_load_zero_copy(
		unsafe.Pointer(unsafe.SliceData(mapped)),
		C.size_t(len(mapped)),
		&meta,
		&unsupported,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if h == nil {
		_ = syscall.Munmap(mapped)
		if unsupported != 0 {
			return nil, wrapCErr(ErrSymbolNotAvailable, C.GoString(&errBuf[0]))
		}
		return nil, wrapCErr(ErrLoadModel, C.GoString(&errBuf[0]))
	}

	m := newModel(h, &meta)
	m.mmapData = mapped
	return m, nil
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
	mmapData := m.mmapData
	pinner := m.pinner
	m.handle = nil
	m.mmapData = nil
	m.pinnedBuf = nil
	m.pinner = nil
	m.mu.Unlock()

	if h != nil {
		runtime.SetFinalizer(m, nil)
		C.cb_model_delete(h)
	}
	if pinner != nil {
		pinner.Unpin()
	}
	var mmapErr error
	if mmapData != nil {
		mmapErr = syscall.Munmap(mmapData)
	}
	return mmapErr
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
