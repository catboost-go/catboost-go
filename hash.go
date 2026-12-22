//go:build cgo && (linux || darwin)

package catboost

/*
#include "bridge.h"
*/
import "C"

import (
	"runtime"
	"sync"
	"unsafe"
)

const (
	pooledHashArenaBytes = 1024
	pooledHashCount      = 64
)

type hashBatchScratch struct {
	arena   [pooledHashArenaBytes]byte
	lengths [pooledHashCount]C.size_t
}

var hashScratchPool = sync.Pool{
	New: func() any {
		return new(hashBatchScratch)
	},
}

// HashCatFeature computes the 32-bit CatBoost hash for a string categorical feature value
// without allocating a null-terminated C string.
//
// The returned hash can be cached or passed directly into [Model.PredictFlat].
// HashCatFeature automatically initializes libcatboostmodel on first use if needed;
// call [Init] at startup to handle library load errors explicitly.
func HashCatFeature(s string) int32 {
	if !loaderReady.Load() {
		if err := ensureLoaded(); err != nil {
			panic(err)
		}
	}

	var ptr *C.char
	if len(s) > 0 {
		ptr = (*C.char)(unsafe.Pointer(unsafe.StringData(s)))
	}
	h := int32(C.cb_hash_cat_string(ptr, C.size_t(len(s))))
	runtime.KeepAlive(s)
	return h
}

// HashIntCatFeature computes the 32-bit CatBoost hash for an integer categorical feature value
// via CatBoost's native GetIntegerCatFeatureHash.
//
// HashIntCatFeature automatically initializes libcatboostmodel on first use if needed;
// call [Init] at startup to handle library load errors explicitly.
func HashIntCatFeature(val int64) int32 {
	if !loaderReady.Load() {
		if err := ensureLoaded(); err != nil {
			panic(err)
		}
	}
	return int32(C.cb_hash_cat_int(C.longlong(val)))
}

// HashCatFeatures computes 32-bit CatBoost hashes for a slice of string categorical values
// in a single CGO call. If cap(dst) >= len(values), dst is reused without allocating a new output slice.
func HashCatFeatures(values []string, dst []int32) []int32 {
	n := len(values)
	if n == 0 {
		if dst == nil {
			return []int32{}
		}
		return dst[:0]
	}

	if !loaderReady.Load() {
		if err := ensureLoaded(); err != nil {
			panic(err)
		}
	}

	if cap(dst) >= n {
		dst = dst[:n]
	} else {
		dst = make([]int32, n)
	}

	var totalBytes int
	for _, s := range values {
		totalBytes += len(s)
	}

	var scratch *hashBatchScratch
	var arena []byte
	var lengths []C.size_t

	if totalBytes <= pooledHashArenaBytes && n <= pooledHashCount {
		scratch = hashScratchPool.Get().(*hashBatchScratch)
		arena = scratch.arena[:totalBytes]
		lengths = scratch.lengths[:n]
	} else {
		arena = make([]byte, totalBytes)
		lengths = make([]C.size_t, n)
	}

	pos := 0
	for i, s := range values {
		copy(arena[pos:], s)
		lengths[i] = C.size_t(len(s))
		pos += len(s)
	}

	var arenaPtr *C.char
	if len(arena) > 0 {
		arenaPtr = (*C.char)(unsafe.Pointer(unsafe.SliceData(arena)))
	}

	C.cb_hash_cat_strings_batch(
		arenaPtr,
		unsafe.SliceData(lengths),
		C.size_t(n),
		(*C.int32_t)(unsafe.SliceData(dst)),
	)
	runtime.KeepAlive(arena)
	runtime.KeepAlive(lengths)
	if scratch != nil {
		hashScratchPool.Put(scratch)
	}
	return dst
}
