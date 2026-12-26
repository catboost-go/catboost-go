//go:build cgo && (linux || darwin)

package catboost

/*
#include "bridge.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

const (
	maxPooledFloats  = 1 << 20 // 1M float32 (~4 MiB)
	maxPooledArena   = 1 << 20 // 1 MiB string arena
	maxPooledOffsets = 1 << 18 // 256K string offsets / lengths
	maxPooledEmbDims = 1024
)

type batchScratch struct {
	floats      []float32
	catArena    []byte
	catOffsets  []C.size_t
	textArena   []byte
	textOffsets []C.size_t
	embFloats   []float32
	embDims     []C.size_t
}

var batchScratchPool = sync.Pool{
	New: func() any {
		return &batchScratch{}
	},
}

func acquireBatchScratch() *batchScratch {
	return batchScratchPool.Get().(*batchScratch)
}

func releaseBatchScratch(s *batchScratch) {
	if cap(s.floats) > maxPooledFloats {
		s.floats = nil
	}
	if cap(s.catArena) > maxPooledArena {
		s.catArena = nil
	}
	if cap(s.catOffsets) > maxPooledOffsets {
		s.catOffsets = nil
	}
	if cap(s.textArena) > maxPooledArena {
		s.textArena = nil
	}
	if cap(s.textOffsets) > maxPooledOffsets {
		s.textOffsets = nil
	}
	if cap(s.embFloats) > maxPooledFloats {
		s.embFloats = nil
	}
	if cap(s.embDims) > maxPooledEmbDims {
		s.embDims = nil
	}
	batchScratchPool.Put(s)
}

// Predict evaluates the model on a batch of documents with float and string categorical features
// in a single CGO call, allocating only the returned prediction slice.
//
// When the model uses 0 categorical features, cats may be nil, empty, or a slice of empty rows;
// categorical marshaling is skipped completely.
func (m *Model) Predict(floats [][]float32, cats [][]string) ([]float64, error) {
	return m.predictBatch(floats, cats, nil, nil, false, 0, 0)
}

// PredictStaged evaluates only the trees in the half-open range [treeStart, treeEnd)
// on a batch of documents with float and string categorical features in a single CGO call.
func (m *Model) PredictStaged(floats [][]float32, cats [][]string, treeStart, treeEnd int) ([]float64, error) {
	return m.predictBatch(floats, cats, nil, nil, true, treeStart, treeEnd)
}

// PredictSingle evaluates the model on a single document, allocating only the returned prediction slice.
func (m *Model) PredictSingle(floats []float32, cats []string) ([]float64, error) {
	return m.predictSingleDoc(floats, cats, nil, false)
}

// PredictText evaluates the model on a batch of documents containing float, categorical,
// and raw text features in a single CGO call.
func (m *Model) PredictText(floats [][]float32, cats [][]string, texts [][]string) ([]float64, error) {
	return m.predictBatch(floats, cats, texts, nil, false, 0, 0)
}

// PredictTextStaged evaluates trees in [treeStart, treeEnd) on a batch with text features.
func (m *Model) PredictTextStaged(floats [][]float32, cats [][]string, texts [][]string, treeStart, treeEnd int) ([]float64, error) {
	return m.predictBatch(floats, cats, texts, nil, true, treeStart, treeEnd)
}

// PredictSingleText evaluates the model on a single document containing text features,
// allocating only the returned prediction slice.
func (m *Model) PredictSingleText(floats []float32, cats []string, texts []string) ([]float64, error) {
	return m.predictSingleDoc(floats, cats, texts, true)
}

// PredictEmbeddings evaluates the model on a batch of documents containing float, categorical,
// text, and dense embedding features in a single CGO call.
func (m *Model) PredictEmbeddings(floats [][]float32, cats [][]string, texts [][]string, embeddings [][][]float32) ([]float64, error) {
	return m.predictBatch(floats, cats, texts, embeddings, false, 0, 0)
}

// PredictEmbeddingsStaged evaluates trees in [treeStart, treeEnd) on a batch with embedding features.
func (m *Model) PredictEmbeddingsStaged(
	floats [][]float32,
	cats [][]string,
	texts [][]string,
	embeddings [][][]float32,
	treeStart, treeEnd int,
) ([]float64, error) {
	return m.predictBatch(floats, cats, texts, embeddings, true, treeStart, treeEnd)
}

// PredictSpecificClass evaluates a single target classID in [0, m.DimensionsCount()-1]
// on a batch of documents with float and string categorical features in a single CGO call,
// allocating only the returned prediction slice of length nDocs.
func (m *Model) PredictSpecificClass(floats [][]float32, cats [][]string, classID int) ([]float64, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}
	if m.textCount > 0 || m.embeddingCount > 0 {
		return nil, fmt.Errorf("%w: PredictSpecificClass does not support models with text (%d) or embedding (%d) features",
			ErrInvalidBatch, m.textCount, m.embeddingCount)
	}
	if classID < 0 || classID >= m.dimensions {
		return nil, fmt.Errorf("%w: classID %d out of range [0, %d)", ErrInvalidBatch, classID, m.dimensions)
	}

	nDocs, hasAnyInput := resolveBatchDocCount(floats, cats, nil, nil)
	if !hasAnyInput || nDocs == 0 {
		return []float64{}, nil
	}

	scratch := acquireBatchScratch()
	defer releaseBatchScratch(scratch)

	flatFloats, err := packFloatMatrix(floats, nDocs, m.floatCount, scratch)
	if err != nil {
		return nil, err
	}

	var floatPtr *C.float
	if len(flatFloats) > 0 {
		floatPtr = (*C.float)(unsafe.SliceData(flatFloats))
	}

	if m.catCount == 0 {
		if err := validateEmptyStringMatrix("categorical", cats, nDocs); err != nil {
			return nil, err
		}
		preds := make([]float64, nDocs)
		errBuf := getErrBuf()
		status := C.cb_predict_specific_class_hashed(
			m.handle,
			C.size_t(nDocs),
			floatPtr,
			C.size_t(m.floatCount),
			nil,
			0,
			C.int(classID),
			(*C.double)(unsafe.SliceData(preds)),
			C.size_t(nDocs),
			&errBuf[0],
			C.size_t(cErrBufSize),
		)
		runtime.KeepAlive(flatFloats)
		runtime.KeepAlive(preds)

		if status != C.CB_OK {
			msg := C.GoString(&errBuf[0])
			putErrBuf(errBuf)
			if status == C.CB_ERR_UNSUPPORTED {
				return nil, wrapCErr(ErrSymbolNotAvailable, msg)
			}
			return nil, wrapCErr(ErrPredict, msg)
		}
		putErrBuf(errBuf)
		return preds, nil
	}

	catPacked, catLengths, err := packLengthStringMatrix("categorical", cats, nDocs, m.catCount, &scratch.catArena, &scratch.catOffsets)
	if err != nil {
		return nil, err
	}

	preds := make([]float64, nDocs)
	var catPackedPtr *C.char
	if len(catPacked) > 0 {
		catPackedPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(catPacked)))
	}

	errBuf := getErrBuf()
	status := C.cb_predict_specific_class_packed_cats(
		m.handle,
		C.size_t(nDocs),
		floatPtr,
		C.size_t(m.floatCount),
		catPackedPtr,
		unsafe.SliceData(catLengths),
		C.size_t(m.catCount),
		C.int(classID),
		(*C.double)(unsafe.SliceData(preds)),
		C.size_t(nDocs),
		&errBuf[0],
		C.size_t(cErrBufSize),
	)
	runtime.KeepAlive(flatFloats)
	runtime.KeepAlive(catPacked)
	runtime.KeepAlive(catLengths)
	runtime.KeepAlive(preds)

	if status != C.CB_OK {
		msg := C.GoString(&errBuf[0])
		putErrBuf(errBuf)
		if status == C.CB_ERR_UNSUPPORTED {
			return nil, wrapCErr(ErrSymbolNotAvailable, msg)
		}
		return nil, wrapCErr(ErrPredict, msg)
	}
	putErrBuf(errBuf)
	return preds, nil
}

// ReshapePredictions slices a flat prediction vector of length nDocs * PredictionDimensionsCount()
// into per-document sub-slices without copying the underlying float64 values.
func (m *Model) ReshapePredictions(preds []float64) ([][]float64, error) {
	dims := m.PredictionDimensionsCount()
	if dims <= 0 {
		return nil, fmt.Errorf("%w: invalid prediction dimension %d", ErrInvalidBatch, dims)
	}
	if len(preds)%dims != 0 {
		return nil, fmt.Errorf("%w: len(preds)=%d is not divisible by prediction dimension %d",
			ErrInvalidBatch, len(preds), dims)
	}
	nDocs := len(preds) / dims
	out := make([][]float64, nDocs)
	for i := range nDocs {
		start := i * dims
		end := start + dims
		out[i] = preds[start:end:end]
	}
	return out, nil
}

func (m *Model) predictSingleDoc(floats []float32, cats []string, texts []string, withText bool) ([]float64, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}
	if m.embeddingCount > 0 {
		return nil, fmt.Errorf("%w: model expects %d embedding features; use PredictEmbeddings",
			ErrInvalidBatch, m.embeddingCount)
	}
	if !withText && m.textCount > 0 {
		return nil, fmt.Errorf("%w: model expects %d text features; use PredictSingleText or PredictText",
			ErrInvalidBatch, m.textCount)
	}
	if len(floats) != m.floatCount {
		return nil, fmt.Errorf("%w: got %d float features, want %d", ErrInvalidBatch, len(floats), m.floatCount)
	}
	if len(cats) != m.catCount {
		return nil, fmt.Errorf("%w: got %d categorical features, want %d", ErrInvalidBatch, len(cats), m.catCount)
	}
	if withText && len(texts) != m.textCount {
		return nil, fmt.Errorf("%w: got %d text features, want %d", ErrInvalidBatch, len(texts), m.textCount)
	}

	preds := make([]float64, m.predictionDims)

	var floatPtr *C.float
	if len(floats) > 0 {
		floatPtr = (*C.float)(unsafe.SliceData(floats))
	}

	if !withText && m.textCount == 0 {
		errBuf := getErrBuf()
		var predOK bool
		if m.catCount == 0 {
			predOK = bool(C.cb_predict_flat_hashed(
				m.handle,
				1,
				floatPtr,
				C.size_t(m.floatCount),
				nil,
				0,
				(*C.double)(unsafe.SliceData(preds)),
				C.size_t(len(preds)),
				&errBuf[0],
				C.size_t(cErrBufSize),
			))
		} else {
			scratch := acquireBatchScratch()
			catPacked, catLengths := packLengthStringRow(cats, &scratch.catArena, &scratch.catOffsets)
			var catPackedPtr *C.char
			if len(catPacked) > 0 {
				catPackedPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(catPacked)))
			}
			predOK = bool(C.cb_predict_packed_cats(
				m.handle,
				1,
				floatPtr,
				C.size_t(m.floatCount),
				catPackedPtr,
				unsafe.SliceData(catLengths),
				C.size_t(m.catCount),
				(*C.double)(unsafe.SliceData(preds)),
				C.size_t(len(preds)),
				&errBuf[0],
				C.size_t(cErrBufSize),
			))
			runtime.KeepAlive(catPacked)
			runtime.KeepAlive(catLengths)
			releaseBatchScratch(scratch)
		}
		runtime.KeepAlive(floats)
		runtime.KeepAlive(preds)

		if !predOK {
			msg := C.GoString(&errBuf[0])
			putErrBuf(errBuf)
			return nil, wrapCErr(ErrPredict, msg)
		}
		putErrBuf(errBuf)
		return preds, nil
	}

	scratch := acquireBatchScratch()
	defer releaseBatchScratch(scratch)

	var catArenaPtr *C.char
	var catOffsetsPtr *C.size_t
	var catArena []byte
	var catOffsets []C.size_t
	if m.catCount > 0 {
		catArena, catOffsets = packNullTermStringRow(cats, &scratch.catArena, &scratch.catOffsets)
		catArenaPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(catArena)))
		catOffsetsPtr = unsafe.SliceData(catOffsets)
	}

	var textArenaPtr *C.char
	var textOffsetsPtr *C.size_t
	var textArena []byte
	var textOffsets []C.size_t
	if m.textCount > 0 {
		textArena, textOffsets = packNullTermStringRow(texts, &scratch.textArena, &scratch.textOffsets)
		textArenaPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(textArena)))
		textOffsetsPtr = unsafe.SliceData(textOffsets)
	}

	errBuf := getErrBuf()
	status := C.cb_predict_ex(
		m.handle,
		1,
		0,
		0,
		0,
		floatPtr,
		C.size_t(m.floatCount),
		catArenaPtr,
		catOffsetsPtr,
		C.size_t(m.catCount),
		textArenaPtr,
		textOffsetsPtr,
		C.size_t(m.textCount),
		nil,
		nil,
		0,
		(*C.double)(unsafe.SliceData(preds)),
		C.size_t(len(preds)),
		&errBuf[0],
		C.size_t(cErrBufSize),
	)
	runtime.KeepAlive(floats)
	runtime.KeepAlive(catArena)
	runtime.KeepAlive(catOffsets)
	runtime.KeepAlive(textArena)
	runtime.KeepAlive(textOffsets)
	runtime.KeepAlive(preds)

	if status != C.CB_OK {
		msg := C.GoString(&errBuf[0])
		putErrBuf(errBuf)
		if status == C.CB_ERR_UNSUPPORTED {
			return nil, wrapCErr(ErrSymbolNotAvailable, msg)
		}
		return nil, wrapCErr(ErrPredict, msg)
	}
	putErrBuf(errBuf)
	return preds, nil
}

func (m *Model) predictBatch(
	floats [][]float32,
	cats [][]string,
	texts [][]string,
	embeddings [][][]float32,
	useStaged bool,
	treeStart, treeEnd int,
) ([]float64, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.handle == nil {
		return nil, ErrModelClosed
	}

	if useStaged && (treeStart < 0 || treeEnd < treeStart || treeEnd > m.treeCount) {
		return nil, fmt.Errorf("%w: invalid tree range [%d, %d) for model with %d trees",
			ErrInvalidBatch, treeStart, treeEnd, m.treeCount)
	}

	nDocs, hasAnyInput := resolveBatchDocCount(floats, cats, texts, embeddings)
	if !hasAnyInput || nDocs == 0 {
		return []float64{}, nil
	}

	scratch := acquireBatchScratch()
	defer releaseBatchScratch(scratch)

	flatFloats, err := packFloatMatrix(floats, nDocs, m.floatCount, scratch)
	if err != nil {
		return nil, err
	}

	var floatPtr *C.float
	if len(flatFloats) > 0 {
		floatPtr = (*C.float)(unsafe.SliceData(flatFloats))
	}

	// Fast path 1: float-only model (0 categorical, 0 text, 0 embedding).
	if m.catCount == 0 && m.textCount == 0 && m.embeddingCount == 0 {
		if err := validateEmptyStringMatrix("categorical", cats, nDocs); err != nil {
			return nil, err
		}
		if err := validateEmptyStringMatrix("text", texts, nDocs); err != nil {
			return nil, err
		}
		if err := validateEmptyEmbeddingMatrix(embeddings, nDocs); err != nil {
			return nil, err
		}

		resultSize, ok := mulIntChecked(nDocs, m.predictionDims)
		if !ok {
			return nil, fmt.Errorf("%w: output dimension overflow (%d docs * %d dims)",
				ErrInvalidBatch, nDocs, m.predictionDims)
		}
		preds := make([]float64, resultSize)

		errBuf := getErrBuf()
		var predOK bool
		if useStaged {
			predOK = bool(C.cb_predict_flat_staged(
				m.handle,
				C.size_t(nDocs),
				C.size_t(treeStart),
				C.size_t(treeEnd),
				floatPtr,
				C.size_t(m.floatCount),
				(*C.double)(unsafe.SliceData(preds)),
				C.size_t(resultSize),
				&errBuf[0],
				C.size_t(cErrBufSize),
			))
		} else {
			predOK = bool(C.cb_predict_flat_hashed(
				m.handle,
				C.size_t(nDocs),
				floatPtr,
				C.size_t(m.floatCount),
				nil,
				0,
				(*C.double)(unsafe.SliceData(preds)),
				C.size_t(resultSize),
				&errBuf[0],
				C.size_t(cErrBufSize),
			))
		}
		runtime.KeepAlive(flatFloats)
		runtime.KeepAlive(preds)

		if !predOK {
			msg := C.GoString(&errBuf[0])
			putErrBuf(errBuf)
			return nil, wrapCErr(ErrPredict, msg)
		}
		putErrBuf(errBuf)
		return preds, nil
	}

	// Fast path 2: tabular float + categorical model (no text, no embeddings, non-staged).
	// Uses length-delimited string packing (binary-safe, no NUL terminators) and hashes
	// inside C with per-column deduplication in a single CGO call (1 Go heap alloc: preds).
	if !useStaged && m.catCount > 0 && m.textCount == 0 && m.embeddingCount == 0 {
		if err := validateEmptyStringMatrix("text", texts, nDocs); err != nil {
			return nil, err
		}
		if err := validateEmptyEmbeddingMatrix(embeddings, nDocs); err != nil {
			return nil, err
		}

		catPacked, catLengths, err := packLengthStringMatrix("categorical", cats, nDocs, m.catCount, &scratch.catArena, &scratch.catOffsets)
		if err != nil {
			return nil, err
		}

		resultSize, ok := mulIntChecked(nDocs, m.predictionDims)
		if !ok {
			return nil, fmt.Errorf("%w: output dimension overflow (%d docs * %d dims)",
				ErrInvalidBatch, nDocs, m.predictionDims)
		}
		preds := make([]float64, resultSize)

		var catPackedPtr *C.char
		if len(catPacked) > 0 {
			catPackedPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(catPacked)))
		}

		errBuf := getErrBuf()
		predOK := bool(C.cb_predict_packed_cats(
			m.handle,
			C.size_t(nDocs),
			floatPtr,
			C.size_t(m.floatCount),
			catPackedPtr,
			unsafe.SliceData(catLengths),
			C.size_t(m.catCount),
			(*C.double)(unsafe.SliceData(preds)),
			C.size_t(resultSize),
			&errBuf[0],
			C.size_t(cErrBufSize),
		))
		runtime.KeepAlive(flatFloats)
		runtime.KeepAlive(catPacked)
		runtime.KeepAlive(catLengths)
		runtime.KeepAlive(preds)

		if !predOK {
			msg := C.GoString(&errBuf[0])
			putErrBuf(errBuf)
			return nil, wrapCErr(ErrPredict, msg)
		}
		putErrBuf(errBuf)
		return preds, nil
	}

	// General path: staged categorical, text, and/or embedding evaluation (all pooled -> 1 Go heap alloc: preds).
	catArena, catOffsets, err := packNullTermStringMatrix("categorical", cats, nDocs, m.catCount, &scratch.catArena, &scratch.catOffsets)
	if err != nil {
		return nil, err
	}

	textArena, textOffsets, err := packNullTermStringMatrix("text", texts, nDocs, m.textCount, &scratch.textArena, &scratch.textOffsets)
	if err != nil {
		return nil, err
	}

	flatEmbs, embDims, err := packEmbeddingTensor(embeddings, nDocs, m.embeddingCount, scratch)
	if err != nil {
		return nil, err
	}

	resultSize, ok := mulIntChecked(nDocs, m.predictionDims)
	if !ok {
		return nil, fmt.Errorf("%w: output dimension overflow (%d docs * %d dims)",
			ErrInvalidBatch, nDocs, m.predictionDims)
	}
	preds := make([]float64, resultSize)

	var catArenaPtr *C.char
	var catOffsetsPtr *C.size_t
	if m.catCount > 0 {
		catArenaPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(catArena)))
		catOffsetsPtr = unsafe.SliceData(catOffsets)
	}

	var textArenaPtr *C.char
	var textOffsetsPtr *C.size_t
	if m.textCount > 0 {
		textArenaPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(textArena)))
		textOffsetsPtr = unsafe.SliceData(textOffsets)
	}

	var embPtr *C.float
	var embDimsPtr *C.size_t
	if m.embeddingCount > 0 {
		if len(flatEmbs) > 0 {
			embPtr = (*C.float)(unsafe.SliceData(flatEmbs))
		}
		embDimsPtr = unsafe.SliceData(embDims)
	}

	stagedFlag := C.int(0)
	if useStaged {
		stagedFlag = 1
	}

	errBuf := getErrBuf()
	status := C.cb_predict_ex(
		m.handle,
		C.size_t(nDocs),
		stagedFlag,
		C.size_t(treeStart),
		C.size_t(treeEnd),
		floatPtr,
		C.size_t(m.floatCount),
		catArenaPtr,
		catOffsetsPtr,
		C.size_t(m.catCount),
		textArenaPtr,
		textOffsetsPtr,
		C.size_t(m.textCount),
		embPtr,
		embDimsPtr,
		C.size_t(m.embeddingCount),
		(*C.double)(unsafe.SliceData(preds)),
		C.size_t(resultSize),
		&errBuf[0],
		C.size_t(cErrBufSize),
	)
	runtime.KeepAlive(flatFloats)
	runtime.KeepAlive(catArena)
	runtime.KeepAlive(catOffsets)
	runtime.KeepAlive(textArena)
	runtime.KeepAlive(textOffsets)
	runtime.KeepAlive(flatEmbs)
	runtime.KeepAlive(embDims)
	runtime.KeepAlive(preds)

	if status != C.CB_OK {
		msg := C.GoString(&errBuf[0])
		putErrBuf(errBuf)
		if status == C.CB_ERR_UNSUPPORTED {
			return nil, wrapCErr(ErrSymbolNotAvailable, msg)
		}
		return nil, wrapCErr(ErrPredict, msg)
	}
	putErrBuf(errBuf)
	return preds, nil
}

func resolveBatchDocCount(
	floats [][]float32,
	cats [][]string,
	texts [][]string,
	embeddings [][][]float32,
) (int, bool) {
	if len(floats) > 0 {
		return len(floats), true
	}
	if len(cats) > 0 {
		return len(cats), true
	}
	if len(texts) > 0 {
		return len(texts), true
	}
	if len(embeddings) > 0 {
		return len(embeddings), true
	}
	if floats != nil || cats != nil || texts != nil || embeddings != nil {
		return 0, true
	}
	return 0, false
}

func packFloatMatrix(rows [][]float32, nDocs, floatCount int, scratch *batchScratch) ([]float32, error) {
	if floatCount == 0 {
		if len(rows) != 0 && len(rows) != nDocs {
			return nil, fmt.Errorf("%w: float batch length %d does not match document count %d",
				ErrInvalidBatch, len(rows), nDocs)
		}
		for i, row := range rows {
			if len(row) != 0 {
				return nil, fmt.Errorf("%w: float row %d has %d features, model expects 0",
					ErrInvalidBatch, i, len(row))
			}
		}
		return nil, nil
	}

	if len(rows) != nDocs {
		return nil, fmt.Errorf("%w: got %d float rows, want %d", ErrInvalidBatch, len(rows), nDocs)
	}
	need, ok := mulIntChecked(nDocs, floatCount)
	if !ok {
		return nil, fmt.Errorf("%w: float batch dimension overflow (%d docs * %d features)",
			ErrInvalidBatch, nDocs, floatCount)
	}
	var flat []float32
	if cap(scratch.floats) >= need {
		flat = scratch.floats[:need]
	} else {
		flat = make([]float32, need)
		scratch.floats = flat
	}
	for i, row := range rows {
		if len(row) != floatCount {
			return nil, fmt.Errorf("%w: float row %d has %d features, want %d",
				ErrInvalidBatch, i, len(row), floatCount)
		}
		copy(flat[i*floatCount:(i+1)*floatCount], row)
	}
	return flat, nil
}

func validateEmptyStringMatrix(kind string, rows [][]string, nDocs int) error {
	if len(rows) == 0 {
		return nil
	}
	if len(rows) != nDocs {
		return fmt.Errorf("%w: %s batch length %d does not match document count %d",
			ErrInvalidBatch, kind, len(rows), nDocs)
	}
	for i, row := range rows {
		if len(row) != 0 {
			return fmt.Errorf("%w: %s row %d has %d features, model expects 0",
				ErrInvalidBatch, kind, i, len(row))
		}
	}
	return nil
}

func validateEmptyEmbeddingMatrix(rows [][][]float32, nDocs int) error {
	if len(rows) == 0 {
		return nil
	}
	if len(rows) != nDocs {
		return fmt.Errorf("%w: embedding batch length %d does not match document count %d",
			ErrInvalidBatch, len(rows), nDocs)
	}
	for i, row := range rows {
		if len(row) != 0 {
			return fmt.Errorf("%w: embedding row %d has %d features, model expects 0",
				ErrInvalidBatch, i, len(row))
		}
	}
	return nil
}

func packLengthStringRow(row []string, arenaSlot *[]byte, lenSlot *[]C.size_t) ([]byte, []C.size_t) {
	n := len(row)
	var totalBytes int
	for _, s := range row {
		totalBytes += len(s)
	}

	var arena []byte
	if cap(*arenaSlot) >= totalBytes {
		arena = (*arenaSlot)[:totalBytes]
	} else {
		arena = make([]byte, totalBytes)
		*arenaSlot = arena
	}

	var lengths []C.size_t
	if cap(*lenSlot) >= n {
		lengths = (*lenSlot)[:n]
	} else {
		lengths = make([]C.size_t, n)
		*lenSlot = lengths
	}

	pos := 0
	for i, s := range row {
		lengths[i] = C.size_t(len(s))
		copy(arena[pos:], s)
		pos += len(s)
	}
	return arena, lengths
}

func packNullTermStringRow(row []string, arenaSlot *[]byte, offSlot *[]C.size_t) ([]byte, []C.size_t) {
	n := len(row)
	var totalBytes int
	for _, s := range row {
		totalBytes += len(s) + 1
	}

	var arena []byte
	if cap(*arenaSlot) >= totalBytes {
		arena = (*arenaSlot)[:totalBytes]
	} else {
		arena = make([]byte, totalBytes)
		*arenaSlot = arena
	}

	var offsets []C.size_t
	if cap(*offSlot) >= n {
		offsets = (*offSlot)[:n]
	} else {
		offsets = make([]C.size_t, n)
		*offSlot = offsets
	}

	pos := 0
	for i, s := range row {
		offsets[i] = C.size_t(pos)
		copy(arena[pos:], s)
		arena[pos+len(s)] = 0
		pos += len(s) + 1
	}
	return arena, offsets
}

func packLengthStringMatrix(
	kind string,
	rows [][]string,
	nDocs, featCount int,
	arenaSlot *[]byte,
	lenSlot *[]C.size_t,
) ([]byte, []C.size_t, error) {
	if len(rows) != nDocs {
		return nil, nil, fmt.Errorf("%w: got %d %s rows, want %d",
			ErrInvalidBatch, len(rows), kind, nDocs)
	}
	totalCells, ok := mulIntChecked(nDocs, featCount)
	if !ok {
		return nil, nil, fmt.Errorf("%w: %s batch dimension overflow (%d docs * %d features)",
			ErrInvalidBatch, kind, nDocs, featCount)
	}

	var totalBytes int
	for i, row := range rows {
		if len(row) != featCount {
			return nil, nil, fmt.Errorf("%w: %s row %d has %d features, want %d",
				ErrInvalidBatch, kind, i, len(row), featCount)
		}
		for _, s := range row {
			totalBytes += len(s)
		}
	}

	var arena []byte
	if cap(*arenaSlot) >= totalBytes {
		arena = (*arenaSlot)[:totalBytes]
	} else {
		arena = make([]byte, totalBytes)
		*arenaSlot = arena
	}

	var lengths []C.size_t
	if cap(*lenSlot) >= totalCells {
		lengths = (*lenSlot)[:totalCells]
	} else {
		lengths = make([]C.size_t, totalCells)
		*lenSlot = lengths
	}

	pos := 0
	cell := 0
	for _, row := range rows {
		for _, s := range row {
			lengths[cell] = C.size_t(len(s))
			copy(arena[pos:], s)
			pos += len(s)
			cell++
		}
	}
	return arena, lengths, nil
}

func packNullTermStringMatrix(
	kind string,
	rows [][]string,
	nDocs, featCount int,
	arenaSlot *[]byte,
	offSlot *[]C.size_t,
) ([]byte, []C.size_t, error) {
	if featCount == 0 {
		return nil, nil, validateEmptyStringMatrix(kind, rows, nDocs)
	}
	if len(rows) != nDocs {
		return nil, nil, fmt.Errorf("%w: got %d %s rows, want %d",
			ErrInvalidBatch, len(rows), kind, nDocs)
	}

	totalCells, ok := mulIntChecked(nDocs, featCount)
	if !ok {
		return nil, nil, fmt.Errorf("%w: %s batch dimension overflow (%d docs * %d features)",
			ErrInvalidBatch, kind, nDocs, featCount)
	}

	var totalBytes int
	for i, row := range rows {
		if len(row) != featCount {
			return nil, nil, fmt.Errorf("%w: %s row %d has %d features, want %d",
				ErrInvalidBatch, kind, i, len(row), featCount)
		}
		for _, s := range row {
			totalBytes += len(s) + 1
		}
	}

	var arena []byte
	if cap(*arenaSlot) >= totalBytes {
		arena = (*arenaSlot)[:totalBytes]
	} else {
		arena = make([]byte, totalBytes)
		*arenaSlot = arena
	}

	var offsets []C.size_t
	if cap(*offSlot) >= totalCells {
		offsets = (*offSlot)[:totalCells]
	} else {
		offsets = make([]C.size_t, totalCells)
		*offSlot = offsets
	}

	pos := 0
	cell := 0
	for _, row := range rows {
		for _, s := range row {
			offsets[cell] = C.size_t(pos)
			copy(arena[pos:], s)
			arena[pos+len(s)] = 0
			pos += len(s) + 1
			cell++
		}
	}
	return arena, offsets, nil
}

func packEmbeddingTensor(rows [][][]float32, nDocs, embCount int, scratch *batchScratch) ([]float32, []C.size_t, error) {
	if embCount == 0 {
		return nil, nil, validateEmptyEmbeddingMatrix(rows, nDocs)
	}
	if len(rows) != nDocs {
		return nil, nil, fmt.Errorf("%w: got %d embedding rows, want %d",
			ErrInvalidBatch, len(rows), nDocs)
	}

	var dims []C.size_t
	if cap(scratch.embDims) >= embCount {
		dims = scratch.embDims[:embCount]
	} else {
		dims = make([]C.size_t, embCount)
		scratch.embDims = dims
	}

	var perDocFloats int
	for e := range embCount {
		if len(rows[0]) != embCount {
			return nil, nil, fmt.Errorf("%w: embedding row 0 has %d features, want %d",
				ErrInvalidBatch, len(rows[0]), embCount)
		}
		d := len(rows[0][e])
		if d == 0 {
			return nil, nil, fmt.Errorf("%w: embedding feature %d has empty vector", ErrInvalidBatch, e)
		}
		dims[e] = C.size_t(d)
		perDocFloats += d
	}

	totalEmbFloats, ok := mulIntChecked(nDocs, perDocFloats)
	if !ok {
		return nil, nil, fmt.Errorf("%w: embedding batch dimension overflow (%d docs * %d values)",
			ErrInvalidBatch, nDocs, perDocFloats)
	}
	var flat []float32
	if cap(scratch.embFloats) >= totalEmbFloats {
		flat = scratch.embFloats[:totalEmbFloats]
	} else {
		flat = make([]float32, totalEmbFloats)
		scratch.embFloats = flat
	}

	pos := 0
	for d, row := range rows {
		if len(row) != embCount {
			return nil, nil, fmt.Errorf("%w: embedding row %d has %d features, want %d",
				ErrInvalidBatch, d, len(row), embCount)
		}
		for e, vec := range row {
			wantDim := int(dims[e])
			if len(vec) != wantDim {
				return nil, nil, fmt.Errorf("%w: embedding row %d feature %d has dim %d, want %d",
					ErrInvalidBatch, d, e, len(vec), wantDim)
			}
			copy(flat[pos:pos+wantDim], vec)
			pos += wantDim
		}
	}
	return flat, dims, nil
}
