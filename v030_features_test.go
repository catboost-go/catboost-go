package catboost_test

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"

	catboost "github.com/catboost-go/catboost-go"
)

func transposeMatrix(rows [][]float32) []float32 {
	if len(rows) == 0 || len(rows[0]) == 0 {
		return nil
	}
	nDocs := len(rows)
	nCols := len(rows[0])
	out := make([]float32, nDocs*nCols)
	for f := range nCols {
		for d := range nDocs {
			out[f*nDocs+d] = rows[d][f]
		}
	}
	return out
}

func TestZeroCopyLoadersMmapAndBuffer(t *testing.T) {
	g := loadGolden(t)
	modelPath := filepath.Join("testdata", g.CatClf.File)
	rawBytes, err := os.ReadFile(modelPath)
	if err != nil {
		t.Fatalf("read %s: %v", modelPath, err)
	}

	if _, err := catboost.LoadFromBufferZeroCopy(nil); !errors.Is(err, catboost.ErrEmptyModelBuffer) {
		t.Fatalf("LoadFromBufferZeroCopy(nil): got %v, want ErrEmptyModelBuffer", err)
	}

	if !catboost.SupportsZeroCopy() {
		// Older shared library (such as 1.2.8): verify graceful ErrSymbolNotAvailable fallback.
		if _, err := catboost.LoadFromMmap(modelPath); !errors.Is(err, catboost.ErrSymbolNotAvailable) {
			t.Fatalf("LoadFromMmap on <1.2.9 lib: got %v, want ErrSymbolNotAvailable", err)
		}
		if _, err := catboost.LoadFromBufferZeroCopy(rawBytes); !errors.Is(err, catboost.ErrSymbolNotAvailable) {
			t.Fatalf("LoadFromBufferZeroCopy on <1.2.9 lib: got %v, want ErrSymbolNotAvailable", err)
		}
		return
	}

	// On >= 1.2.9 / 1.2.10: exercise error handling & full concurrent inference over Mmap and pinned Buffer.
	if _, err := catboost.LoadFromMmap(filepath.Join("testdata", "nonexistent_zc.cbm")); !errors.Is(err, catboost.ErrLoadModel) {
		t.Fatalf("LoadFromMmap(missing): got %v, want ErrLoadModel", err)
	}
	if _, err := catboost.LoadFromMmap("testdata"); !errors.Is(err, catboost.ErrLoadModel) {
		t.Fatalf("LoadFromMmap(dir): got %v, want ErrLoadModel", err)
	}

	tmpEmpty := filepath.Join(t.TempDir(), "empty.cbm")
	if err := os.WriteFile(tmpEmpty, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := catboost.LoadFromMmap(tmpEmpty); !errors.Is(err, catboost.ErrEmptyModelBuffer) {
		t.Fatalf("LoadFromMmap(empty): got %v, want ErrEmptyModelBuffer", err)
	}

	tmpCorrupt := filepath.Join(t.TempDir(), "corrupt.cbm")
	if err := os.WriteFile(tmpCorrupt, []byte("not-a-valid-cbm-payload"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := catboost.LoadFromMmap(tmpCorrupt); !errors.Is(err, catboost.ErrLoadModel) {
		t.Fatalf("LoadFromMmap(corrupt): got %v, want ErrLoadModel", err)
	}
	if _, err := catboost.LoadFromBufferZeroCopy([]byte("not-a-valid-cbm-payload")); !errors.Is(err, catboost.ErrLoadModel) {
		t.Fatalf("LoadFromBufferZeroCopy(corrupt): got %v, want ErrLoadModel", err)
	}

	mMmap, err := catboost.LoadFromMmap(modelPath)
	if err != nil {
		t.Fatalf("LoadFromMmap: %v", err)
	}
	defer mMmap.Close()

	// Allocate a fresh heap buffer and drop local references after LoadFromBufferZeroCopy
	// so forced runtime.GC() verifies runtime.Pinner retention under GOEXPERIMENT=cgocheck2.
	loadPinned := func() *catboost.Model {
		heapCopy := append([]byte(nil), rawBytes...)
		m, loadErr := catboost.LoadFromBufferZeroCopy(heapCopy)
		if loadErr != nil {
			t.Fatalf("LoadFromBufferZeroCopy: %v", loadErr)
		}
		return m
	}
	mPinned := loadPinned()
	defer mPinned.Close()

	runtime.GC()
	runtime.GC()

	gotMmap, err := mMmap.Predict(g.CatClf.Floats, g.CatClf.Cats)
	if err != nil {
		t.Fatalf("mMmap.Predict: %v", err)
	}
	assertCloseSlice(t, "ZeroCopy.Mmap", gotMmap, g.CatClf.Raw, 1e-12)

	var wg sync.WaitGroup
	for range 24 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				scores, pErr := mPinned.Predict(g.CatClf.Floats, g.CatClf.Cats)
				if pErr != nil {
					t.Errorf("mPinned.Predict: %v", pErr)
					return
				}
				for i, w := range g.CatClf.Raw {
					if math.Abs(scores[i]-w) > 1e-12 {
						t.Errorf("score[%d]=%v want %v", i, scores[i], w)
						return
					}
				}
			}
		}()
	}
	runtime.GC()
	wg.Wait()

	if err := mMmap.Close(); err != nil {
		t.Fatalf("mMmap.Close: %v", err)
	}
	if err := mPinned.Close(); err != nil {
		t.Fatalf("mPinned.Close: %v", err)
	}
}

func TestPredictFlatTransposedAndStaged(t *testing.T) {
	g := loadGolden(t)
	fm, err := catboost.LoadFromFile(filepath.Join("testdata", g.FloatReg.File))
	if err != nil {
		t.Fatalf("LoadFromFile: %v", err)
	}
	defer fm.Close()

	nDocs := len(g.FloatReg.Floats)
	colFloats := transposeMatrix(g.FloatReg.Floats)

	dst := make([]float64, nDocs)
	if err := fm.PredictFlatTransposed(nDocs, colFloats, dst); err != nil {
		t.Fatalf("PredictFlatTransposed: %v", err)
	}
	assertCloseSlice(t, "PredictFlatTransposed", dst, g.FloatReg.Raw, 1e-12)

	dstStaged := make([]float64, nDocs)
	if err := fm.PredictFlatTransposedStaged(nDocs, colFloats, 2, 9, dstStaged); err != nil {
		t.Fatalf("PredictFlatTransposedStaged: %v", err)
	}
	assertCloseSlice(t, "PredictFlatTransposedStaged[2,9)", dstStaged, g.FloatReg.Staged2_9, 1e-12)

	allocs := testing.AllocsPerRun(100, func() {
		if err := fm.PredictFlatTransposed(nDocs, colFloats, dst); err != nil {
			t.Fatal(err)
		}
		if err := fm.PredictFlatTransposedStaged(nDocs, colFloats, 2, 9, dstStaged); err != nil {
			t.Fatal(err)
		}
	})
	if !raceEnabled && allocs != 0 {
		t.Fatalf("PredictFlatTransposed* allocated %.2f allocs/op, want 0", allocs)
	}

	// Edge cases & validation
	if err := fm.PredictFlatTransposed(0, nil, nil); err != nil {
		t.Fatalf("PredictFlatTransposed(0): %v", err)
	}
	if err := fm.PredictFlatTransposed(-1, nil, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatTransposed(-1): %v", err)
	}
	if err := fm.PredictFlatTransposed(2, colFloats[:3], dst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatTransposed(bad len): %v", err)
	}
	if err := fm.PredictFlatTransposed(2, make([]float32, 8), dst[:1]); !errors.Is(err, catboost.ErrOutputBufferTooSmall) {
		t.Fatalf("PredictFlatTransposed(small dst): %v", err)
	}
	if err := fm.PredictFlatTransposedStaged(1, make([]float32, 4), 5, 2, dst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatTransposedStaged(bad range): %v", err)
	}

	cm, err := catboost.LoadFromFile(filepath.Join("testdata", g.CatClf.File))
	if err != nil {
		t.Fatal(err)
	}
	defer cm.Close()
	if err := cm.PredictFlatTransposed(1, []float32{1, 2, 3}, dst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictFlatTransposed on cat model: %v", err)
	}
}

func TestPredictSpecificClassAndFlat(t *testing.T) {
	g := loadGolden(t)
	mc, err := catboost.LoadFromFile(filepath.Join("testdata", g.Multiclass.File))
	if err != nil {
		t.Fatalf("LoadFromFile(multiclass): %v", err)
	}
	defer mc.Close()

	nDocs := len(g.Multiclass.Floats)
	nClasses := mc.DimensionsCount()
	flatFloats := flattenFloats(g.Multiclass.Floats)
	flatHashes := flattenCatHashes(g.Multiclass.Cats)

	fullRaw, err := mc.Predict(g.Multiclass.Floats, g.Multiclass.Cats)
	if err != nil {
		t.Fatalf("Predict(full): %v", err)
	}

	for cls := range nClasses {
		wantCol := make([]float64, nDocs)
		for d := range nDocs {
			wantCol[d] = fullRaw[d*nClasses+cls]
		}

		gotHigh, err := mc.PredictSpecificClass(g.Multiclass.Floats, g.Multiclass.Cats, cls)
		if err != nil {
			t.Fatalf("PredictSpecificClass(cls=%d): %v", cls, err)
		}
		assertCloseSlice(t, "PredictSpecificClass(Raw)", gotHigh, wantCol, 1e-12)

		gotFlat := make([]float64, nDocs)
		if err := mc.PredictSpecificClassFlat(nDocs, flatFloats, flatHashes, cls, gotFlat); err != nil {
			t.Fatalf("PredictSpecificClassFlat(cls=%d): %v", cls, err)
		}
		assertCloseSlice(t, "PredictSpecificClassFlat(Raw)", gotFlat, wantCol, 1e-12)
	}

	// Allocation contracts: 0 allocs on Flat, 1 alloc on high-level PredictSpecificClass.
	dst := make([]float64, nDocs)
	flatAllocs := testing.AllocsPerRun(100, func() {
		if err := mc.PredictSpecificClassFlat(nDocs, flatFloats, flatHashes, 1, dst); err != nil {
			t.Fatal(err)
		}
	})
	if !raceEnabled && flatAllocs != 0 {
		t.Fatalf("PredictSpecificClassFlat allocated %.2f allocs/op, want 0", flatAllocs)
	}

	highAllocs := testing.AllocsPerRun(100, func() {
		if _, err := mc.PredictSpecificClass(g.Multiclass.Floats, g.Multiclass.Cats, 1); err != nil {
			t.Fatal(err)
		}
	})
	if !raceEnabled && highAllocs != 1 {
		t.Fatalf("PredictSpecificClass allocated %.2f allocs/op, want 1", highAllocs)
	}

	// Float-only specific class path (classID=0 on 1D regressor) & validation errors.
	fm, err := catboost.LoadFromFile(filepath.Join("testdata", g.FloatReg.File))
	if err != nil {
		t.Fatal(err)
	}
	defer fm.Close()
	fmSpecific, err := fm.PredictSpecificClass(g.FloatReg.Floats, nil, 0)
	if err != nil {
		t.Fatalf("float_reg PredictSpecificClass(0): %v", err)
	}
	assertCloseSlice(t, "float_reg.PredictSpecificClass(0)", fmSpecific, g.FloatReg.Raw, 1e-12)

	if _, err := mc.PredictSpecificClass(nil, nil, 0); err != nil {
		t.Fatalf("PredictSpecificClass(empty): %v", err)
	}
	if err := mc.PredictSpecificClassFlat(0, nil, nil, 0, nil); err != nil {
		t.Fatalf("PredictSpecificClassFlat(0): %v", err)
	}
	if _, err := mc.PredictSpecificClass(g.Multiclass.Floats, g.Multiclass.Cats, -1); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClass(-1): %v", err)
	}
	if _, err := mc.PredictSpecificClass(g.Multiclass.Floats, g.Multiclass.Cats, 3); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClass(out of range): %v", err)
	}
	if err := mc.PredictSpecificClassFlat(-1, nil, nil, 0, nil); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClassFlat(-1): %v", err)
	}
	if err := mc.PredictSpecificClassFlat(nDocs, flatFloats, flatHashes, 99, dst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClassFlat(out of range): %v", err)
	}
	if err := mc.PredictSpecificClassFlat(nDocs, flatFloats[:1], flatHashes, 0, dst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClassFlat(bad floats): %v", err)
	}
	if err := mc.PredictSpecificClassFlat(nDocs, flatFloats, flatHashes[:1], 0, dst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClassFlat(bad cats): %v", err)
	}
	if err := mc.PredictSpecificClassFlat(nDocs, flatFloats, flatHashes, 0, dst[:1]); !errors.Is(err, catboost.ErrOutputBufferTooSmall) {
		t.Fatalf("PredictSpecificClassFlat(small dst): %v", err)
	}

	tm, err := catboost.LoadFromFile(filepath.Join("testdata", g.TextClf.File))
	if err != nil {
		t.Fatal(err)
	}
	defer tm.Close()
	if _, err := tm.PredictSpecificClass(g.TextClf.Floats, g.TextClf.Cats, 0); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClass on text model: %v", err)
	}
	if err := tm.PredictSpecificClassFlat(1, []float32{0.5}, []int32{1}, 0, dst); !errors.Is(err, catboost.ErrInvalidBatch) {
		t.Fatalf("PredictSpecificClassFlat on text model: %v", err)
	}
}
