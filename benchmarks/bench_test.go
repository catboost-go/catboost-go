package benchmarks_test

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"

	catboost "github.com/catboost-go/catboost-go"
	mirecl "github.com/mirecl/catboost-cgo/catboost"
)

func TestBitExactParityWithMirecl(t *testing.T) {
	for _, tc := range []struct {
		file   string
		hasCat bool
	}{
		{file: "bench_float64.cbm", hasCat: false},
		{file: "bench_float64_cat1.cbm", hasCat: true},
	} {
		path := filepath.Join("testdata", tc.file)
		mOld, err := mirecl.LoadFullModelFromFile(path)
		if err != nil {
			t.Fatalf("mirecl load %s: %v", tc.file, err)
		}
		defer mOld.Delete()

		mNew, err := catboost.LoadFromFile(path)
		if err != nil {
			t.Fatalf("catboost-go load %s: %v", tc.file, err)
		}
		defer mNew.Close()

		const nDocs = 512
		rows2D, flatFloats := makeFloatData(nDocs, mNew.FloatFeaturesCount())
		var cats2D [][]string
		var hashes []int32
		if tc.hasCat {
			cats2D, hashes = makeConstCatData(nDocs, "express")
		} else {
			cats2D = makeEmptyCats(nDocs)
		}

		want, err := mOld.Predict(rows2D, cats2D)
		if err != nil {
			t.Fatalf("mirecl Predict: %v", err)
		}
		gotHigh, err := mNew.Predict(rows2D, cats2D)
		if err != nil {
			t.Fatalf("catboost-go Predict: %v", err)
		}
		gotFlat := make([]float64, nDocs)
		if err := mNew.PredictFlat(nDocs, flatFloats, hashes, gotFlat); err != nil {
			t.Fatalf("catboost-go PredictFlat: %v", err)
		}

		for i := range nDocs {
			if math.Abs(gotHigh[i]-want[i]) != 0 || math.Abs(gotFlat[i]-want[i]) != 0 {
				t.Fatalf("%s doc %d mismatch: mirecl=%.17g Predict=%.17g PredictFlat=%.17g",
					tc.file, i, want[i], gotHigh[i], gotFlat[i])
			}
		}
	}
}

var batchSizes = []int{1, 150, 1000, 4000}

func makeFloatData(nDocs, nFloats int) ([][]float32, []float32) {
	flat := make([]float32, nDocs*nFloats)
	for i := range flat {
		flat[i] = float32((i%97)-48) * 0.05
	}
	rows := make([][]float32, nDocs)
	for d := range nDocs {
		start := d * nFloats
		rows[d] = flat[start : start+nFloats : start+nFloats]
	}
	return rows, flat
}

func makeEmptyCats(nDocs int) [][]string {
	return make([][]string, nDocs)
}

func makeConstCatData(nDocs int, val string) ([][]string, []int32) {
	rows := make([][]string, nDocs)
	hashes := make([]int32, nDocs)
	h := catboost.HashCatFeature(val)
	for d := range nDocs {
		rows[d] = []string{val}
		hashes[d] = h
	}
	return rows, hashes
}

func BenchmarkFloatOnly64x100Trees(b *testing.B) {
	modelPath := filepath.Join("testdata", "bench_float64.cbm")

	mOld, err := mirecl.LoadFullModelFromFile(modelPath)
	if err != nil {
		b.Fatalf("mirecl load: %v", err)
	}
	defer mOld.Delete()

	mNew, err := catboost.LoadFromFile(modelPath)
	if err != nil {
		b.Fatalf("catboost-go load: %v", err)
	}
	defer mNew.Close()

	nFloats := mNew.FloatFeaturesCount()

	for _, nDocs := range batchSizes {
		rows2D, flatFloats := makeFloatData(nDocs, nFloats)
		emptyCats := makeEmptyCats(nDocs)
		dst := make([]float64, nDocs)

		b.Run(fmt.Sprintf("docs=%d/mirecl_Predict", nDocs), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				out, err := mOld.Predict(rows2D, emptyCats)
				if err != nil || len(out) != nDocs {
					b.Fatalf("mirecl Predict: len=%d err=%v", len(out), err)
				}
			}
		})

		b.Run(fmt.Sprintf("docs=%d/catboost-go_Predict", nDocs), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				out, err := mNew.Predict(rows2D, emptyCats)
				if err != nil || len(out) != nDocs {
					b.Fatalf("catboost-go Predict: len=%d err=%v", len(out), err)
				}
			}
		})

		b.Run(fmt.Sprintf("docs=%d/catboost-go_PredictFlat", nDocs), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if err := mNew.PredictFlat(nDocs, flatFloats, nil, dst); err != nil {
					b.Fatalf("catboost-go PredictFlat: %v", err)
				}
			}
		})
	}
}

func BenchmarkFloat64Cat1x100Trees(b *testing.B) {
	modelPath := filepath.Join("testdata", "bench_float64_cat1.cbm")

	mOld, err := mirecl.LoadFullModelFromFile(modelPath)
	if err != nil {
		b.Fatalf("mirecl load: %v", err)
	}
	defer mOld.Delete()

	mNew, err := catboost.LoadFromFile(modelPath)
	if err != nil {
		b.Fatalf("catboost-go load: %v", err)
	}
	defer mNew.Close()

	nFloats := mNew.FloatFeaturesCount()

	for _, nDocs := range batchSizes {
		rows2D, flatFloats := makeFloatData(nDocs, nFloats)
		cats2D, prehashed := makeConstCatData(nDocs, "express")
		dynamicHashes := make([]int32, nDocs)
		dst := make([]float64, nDocs)

		b.Run(fmt.Sprintf("docs=%d/mirecl_Predict", nDocs), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				out, err := mOld.Predict(rows2D, cats2D)
				if err != nil || len(out) != nDocs {
					b.Fatalf("mirecl Predict: len=%d err=%v", len(out), err)
				}
			}
		})

		b.Run(fmt.Sprintf("docs=%d/catboost-go_Predict", nDocs), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				out, err := mNew.Predict(rows2D, cats2D)
				if err != nil || len(out) != nDocs {
					b.Fatalf("catboost-go Predict: len=%d err=%v", len(out), err)
				}
			}
		})

		b.Run(fmt.Sprintf("docs=%d/catboost-go_PredictFlat_HashOncePerBatch", nDocs), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				h := catboost.HashCatFeature("express")
				for i := range dynamicHashes {
					dynamicHashes[i] = h
				}
				if err := mNew.PredictFlat(nDocs, flatFloats, dynamicHashes, dst); err != nil {
					b.Fatalf("catboost-go PredictFlat: %v", err)
				}
			}
		})

		b.Run(fmt.Sprintf("docs=%d/catboost-go_PredictFlat_Prehashed", nDocs), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if err := mNew.PredictFlat(nDocs, flatFloats, prehashed, dst); err != nil {
					b.Fatalf("catboost-go PredictFlat: %v", err)
				}
			}
		})
	}
}
