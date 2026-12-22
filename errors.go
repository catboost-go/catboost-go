package catboost

/*
#include <stdlib.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"sync"
)

var (
	// ErrUnsupportedPlatform is returned on platforms other than Linux and macOS.
	ErrUnsupportedPlatform = errors.New("catboost: unsupported platform (only linux and darwin are supported)")

	// ErrLibraryNotFound is returned when libcatboostmodel cannot be found or opened.
	ErrLibraryNotFound = errors.New("catboost: shared library not found")

	// ErrLibraryLoad is returned when dlopen or required symbol binding fails.
	ErrLibraryLoad = errors.New("catboost: failed to load shared library")

	// ErrAlreadyInitialized is returned if Init is called with a different path
	// after the shared library has already been loaded.
	ErrAlreadyInitialized = errors.New("catboost: shared library already initialized with a different path")

	// ErrSymbolNotAvailable is returned when an optional C API function
	// (such as embedding evaluation on older shared libraries) is missing.
	ErrSymbolNotAvailable = errors.New("catboost: C API symbol is not available in loaded shared library")

	// ErrEmptyModelBuffer is returned when LoadFromBuffer receives an empty byte slice.
	ErrEmptyModelBuffer = errors.New("catboost: empty model buffer")

	// ErrLoadModel is returned when loading or parsing a model fails.
	ErrLoadModel = errors.New("catboost: failed to load model")

	// ErrModelClosed is returned when operating on a closed Model.
	ErrModelClosed = errors.New("catboost: model is closed")

	// ErrSetPredictionType is returned when setting the model prediction type fails.
	ErrSetPredictionType = errors.New("catboost: failed to set prediction type")

	// ErrEnableGPU is returned when enabling CUDA evaluation fails.
	ErrEnableGPU = errors.New("catboost: failed to enable GPU evaluation")

	// ErrMetadata is returned when reading model indices or feature names fails.
	ErrMetadata = errors.New("catboost: failed to query model metadata")

	// ErrInvalidBatch is returned when input slices do not match model feature dimensions.
	ErrInvalidBatch = errors.New("catboost: invalid batch dimensions")

	// ErrOutputBufferTooSmall is returned when dst passed to PredictFlat is smaller
	// than nDocs * PredictionDimensionsCount().
	ErrOutputBufferTooSmall = errors.New("catboost: destination slice is too small")

	// ErrPredict is returned when C++ model evaluation returns an error.
	ErrPredict = errors.New("catboost: prediction failed")
)

const cErrBufSize = 512

var cErrBufPool = sync.Pool{
	New: func() any {
		return new([cErrBufSize]C.char)
	},
}

func getErrBuf() *[cErrBufSize]C.char {
	b := cErrBufPool.Get().(*[cErrBufSize]C.char)
	b[0] = 0
	return b
}

func putErrBuf(b *[cErrBufSize]C.char) {
	cErrBufPool.Put(b)
}

func wrapCErr(sentinel error, msg string) error {
	if msg == "" {
		return sentinel
	}
	return fmt.Errorf("%w: %s", sentinel, msg)
}

func mulIntChecked(a, b int) (int, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a == 0 || b == 0 {
		return 0, true
	}
	hi, lo := bits.Mul(uint(a), uint(b))
	if hi != 0 || lo > uint(math.MaxInt) {
		return 0, false
	}
	return int(lo), true
}
