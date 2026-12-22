//go:build cgo && (linux || darwin)

package catboost

/*
#include "bridge.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// PredictFlat evaluates the model on a batch of nDocs documents laid out in contiguous row-major slices,
// writing nDocs * m.PredictionDimensionsCount() scores directly into dst in a single CGO call
// with zero Go heap allocations.
//
// Layout requirements:
//   - flatFloats must have length nDocs * m.FloatFeaturesCount() (or 0 if FloatFeaturesCount() == 0).
//   - flatCatHashes must have length nDocs * m.CatFeaturesCount() (or 0 if CatFeaturesCount() == 0),
//     containing precomputed hashes from [HashCatFeature] or [HashIntCatFeature].
//   - dst must have length >= nDocs * m.PredictionDimensionsCount().
func (m *Model) PredictFlat(nDocs int, flatFloats []float32, flatCatHashes []int32, dst []float64) error {
	if nDocs < 0 {
		return fmt.Errorf("%w: negative document count %d", ErrInvalidBatch, nDocs)
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return ErrModelClosed
	}
	if m.textCount > 0 || m.embeddingCount > 0 {
		return fmt.Errorf("%w: PredictFlat does not support models with text (%d) or embedding (%d) features",
			ErrInvalidBatch, m.textCount, m.embeddingCount)
	}
	if nDocs == 0 {
		return nil
	}

	expectedFloats, ok := mulIntChecked(nDocs, m.floatCount)
	if !ok || len(flatFloats) != expectedFloats {
		return fmt.Errorf("%w: got %d float values, want %d docs * %d features",
			ErrInvalidBatch, len(flatFloats), nDocs, m.floatCount)
	}

	expectedCats, ok := mulIntChecked(nDocs, m.catCount)
	if !ok {
		return fmt.Errorf("%w: categorical batch dimension overflow (%d docs * %d features)",
			ErrInvalidBatch, nDocs, m.catCount)
	}
	if m.catCount == 0 {
		if len(flatCatHashes) != 0 {
			return fmt.Errorf("%w: model expects 0 categorical features, got %d hashed values",
				ErrInvalidBatch, len(flatCatHashes))
		}
	} else if len(flatCatHashes) != expectedCats {
		return fmt.Errorf("%w: got %d categorical hashes, want %d (%d docs * %d features)",
			ErrInvalidBatch, len(flatCatHashes), expectedCats, nDocs, m.catCount)
	}

	resultSize, ok := mulIntChecked(nDocs, m.predictionDims)
	if !ok {
		return fmt.Errorf("%w: output dimension overflow (%d docs * %d dims)",
			ErrInvalidBatch, nDocs, m.predictionDims)
	}
	if len(dst) < resultSize {
		return fmt.Errorf("%w: got len(dst)=%d, need at least %d (%d docs * %d dims)",
			ErrOutputBufferTooSmall, len(dst), resultSize, nDocs, m.predictionDims)
	}

	var floatPtr *C.float
	if len(flatFloats) > 0 {
		floatPtr = (*C.float)(unsafe.SliceData(flatFloats))
	}

	var catPtr *C.int32_t
	if len(flatCatHashes) > 0 {
		catPtr = (*C.int32_t)(unsafe.SliceData(flatCatHashes))
	}

	errBuf := getErrBuf()
	predOK := bool(C.cb_predict_flat_hashed(
		m.handle,
		C.size_t(nDocs),
		floatPtr,
		C.size_t(m.floatCount),
		catPtr,
		C.size_t(m.catCount),
		(*C.double)(unsafe.SliceData(dst)),
		C.size_t(resultSize),
		&errBuf[0],
		C.size_t(cErrBufSize),
	))
	runtime.KeepAlive(flatFloats)
	runtime.KeepAlive(flatCatHashes)
	runtime.KeepAlive(dst)

	if !predOK {
		msg := C.GoString(&errBuf[0])
		putErrBuf(errBuf)
		return wrapCErr(ErrPredict, msg)
	}
	putErrBuf(errBuf)
	return nil
}

// PredictFlatStaged evaluates trees in the half-open range [treeStart, treeEnd) on contiguous flatFloat rows,
// writing nDocs * m.PredictionDimensionsCount() scores directly into dst in a single CGO call.
//
// Note: CatBoost's C API only provides staged evaluation without string allocation for models
// without categorical features (CatFeaturesCount() == 0). For models with categorical features,
// use [Model.PredictStaged].
func (m *Model) PredictFlatStaged(nDocs int, flatFloats []float32, treeStart, treeEnd int, dst []float64) error {
	if nDocs < 0 {
		return fmt.Errorf("%w: negative document count %d", ErrInvalidBatch, nDocs)
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return ErrModelClosed
	}
	if m.catCount > 0 || m.textCount > 0 || m.embeddingCount > 0 {
		return fmt.Errorf("%w: PredictFlatStaged requires a float-only model (cat=%d, text=%d, emb=%d); use PredictStaged",
			ErrInvalidBatch, m.catCount, m.textCount, m.embeddingCount)
	}
	if treeStart < 0 || treeEnd < treeStart || treeEnd > m.treeCount {
		return fmt.Errorf("%w: invalid tree range [%d, %d) for model with %d trees",
			ErrInvalidBatch, treeStart, treeEnd, m.treeCount)
	}
	if nDocs == 0 {
		return nil
	}

	expectedFloats, ok := mulIntChecked(nDocs, m.floatCount)
	if !ok || len(flatFloats) != expectedFloats {
		return fmt.Errorf("%w: got %d float values, want %d docs * %d features",
			ErrInvalidBatch, len(flatFloats), nDocs, m.floatCount)
	}

	resultSize, ok := mulIntChecked(nDocs, m.predictionDims)
	if !ok {
		return fmt.Errorf("%w: output dimension overflow (%d docs * %d dims)",
			ErrInvalidBatch, nDocs, m.predictionDims)
	}
	if len(dst) < resultSize {
		return fmt.Errorf("%w: got len(dst)=%d, need at least %d (%d docs * %d dims)",
			ErrOutputBufferTooSmall, len(dst), resultSize, nDocs, m.predictionDims)
	}

	var floatPtr *C.float
	if len(flatFloats) > 0 {
		floatPtr = (*C.float)(unsafe.SliceData(flatFloats))
	}

	errBuf := getErrBuf()
	predOK := bool(C.cb_predict_flat_staged(
		m.handle,
		C.size_t(nDocs),
		C.size_t(treeStart),
		C.size_t(treeEnd),
		floatPtr,
		C.size_t(m.floatCount),
		(*C.double)(unsafe.SliceData(dst)),
		C.size_t(resultSize),
		&errBuf[0],
		C.size_t(cErrBufSize),
	))
	runtime.KeepAlive(flatFloats)
	runtime.KeepAlive(dst)

	if !predOK {
		msg := C.GoString(&errBuf[0])
		putErrBuf(errBuf)
		return wrapCErr(ErrPredict, msg)
	}
	putErrBuf(errBuf)
	return nil
}
